# CTR (9n_predictor) 引擎实现文档

本文面向 xTask 开发者，描述 CTR 引擎（9n_predictor）基准测试能力的完整实现：
模块结构、数据流、服务部署流程、基准测试流程、proto 依赖和关键设计决策。

用户使用文档见 [ctr_user_guide.md](ctr_user_guide.md)。

## 1. 概述

CTR 引擎对齐 9n-predictor `docker/openeuler24.03-cuda12.8-torch2.10` 镜像构建逻辑和
run.sh 启动流程，在 xTask 中实现端到端的"下载安装包 → 启动 → 基准测试 → 结果处理"能力。

CTR 采用 **allinone 多容器部署**：默认在同一宿主机上以独立容器分别运行 9n_predictor、
9n_proxy、9n_featureserver、9n_remoteps（可选，支持分片）等服务；通过
`deployment.instances` 可将服务分布到多台主机（模拟生产 PS+VM 多机架构，见 7.10）。
**仅 9n_predictor 按硬件类型选镜像**：按启动机器 `hardware_type` 从顶层 `gpu_image_name`/
`cpu_image_name`/`npu_image_name` 选择（predictor 是唯一依赖 NPU/GPU 运行时的服务）；
其余服务（9n_proxy/9n_featureserver/9n_remoteps）始终使用 `cpu_image_name`；
服务级 `image_name` 非空时优先使用（显式覆盖）。

与 xLLM 等引擎的关键差异：

| 维度 | xLLM | CTR (9n_predictor) |
| --- | --- | --- |
| 服务端 | Python 进程 | C++ 二进制（安装包发布） |
| 部署形态 | 单容器 | allinone 多容器（每服务独立容器） |
| 配置方式 | CLI 参数 | gflags 文件 + dict.conf (JSON) |
| 模型注册 | `--served-model-name` | dict.conf JSON 数组 |
| 依赖准备 | download_xllm.sh | 安装包下载（wget + tar 解压，仅 predictor 依赖宿主机硬件） |
| 就绪检测 | HTTP /health | HTTP /brpc_metrics 返回 200（逐服务轮询） |
| 基准测试 | AISBench / EvalScope | ctr_bench（gRPC + TFRecord 分数 diff） |
| 多机 | 支持 | 支持（deployment.instances 服务-主机映射，自管多机不走 ranktable/HCCL） |

**自包含设计**：CTR 基准测试不挂载、不 clone ctr-regression-test 仓库。9n_model_proto
通过容器内 git clone 获取；aipaas PredictResult / TF SequenceExample proto 内联到
`xtask/benchmarks/ctr_bench/protos/`；全部业务逻辑（SequenceExampleClient /
PredictorClient / parse_pbtxt / score_diff）内联到模板文件。

## 2. 模块结构

```text
xtask/
├── core/scheduler.py                        # CTR 分发：allinone 多容器创建/下载/启动/就绪/benchmark/清理
├── serv_fmk/ctr_serv/
│   ├── generate_ctr_serv.py                 # allinone 服务解析+分片展开、下载命令生成、启动脚本生成、多服务就绪检测
│   ├── ctr_predictor_template.sh             # predictor 启动脚本模板（gflags heredoc + dict.conf + nohup）
│   ├── ctr_proxy_template.sh                # proxy 启动脚本模板（gflags heredoc + nohup）
│   ├── ctr_featureserver_template.sh        # featureserver 启动脚本模板（gflags heredoc + nohup）
│   └── ctr_remoteps_template.sh             # remoteps 启动脚本模板（gflags heredoc + ps_id/ps_count 分片 + nohup）
└── benchmarks/ctr_bench/
    ├── generate_ctr_bench_script.py         # 基准测试脚本生成器（模板替换 + proto 复制 + shell 生成）
    ├── templates/ctr_bench_test.py.template # 测试脚本模板（内联全部业务逻辑）
    ├── protos/                              # 内联 proto（6 个文件）
    │   ├── tf_sequence_example.proto
    │   └── aipaas_proto/
    │       ├── types.proto
    │       ├── tensor_shape.proto
    │       ├── resource_handler.proto
    │       ├── tensor.proto
    │       └── predict_result.proto
    └── ctr_bench_postprocess.py             # 结果后处理（性能 QPS/延迟 + 精度 diff 分桶）

config/ctr_config.json                       # CTR_CONFIG 默认值
tests/e2e/ctr/                              # 端到端 YAML 用例（命名规范见 ctr_user_guide.md 3.0 节）
```

## 3. 数据流总览

```text
┌─────────────────────────────────────────────────────────────────┐
│ scheduler.run_scheduler                                          │
│                                                                  │
│  1. 解析 allinone 服务列表（可选过滤 + 分片展开）                 │
│  2. 解析 deployment.instances 服务-主机映射（多机时）             │
│     └─ sync_workspace_to_hosts：workspace 同步到远端主机          │
│  3. 为每服务创建独立容器（predictor 为主容器）                    │
│     ├─ 9n_predictor: SSH 凭据挂载 / GPU / NPU（主容器）           │
│     ├─ 9n_proxy / 9n_featureserver: CPU 镜像 + 端口               │
│     ├─ 9n_remoteps-{0..N-1}: 分片容器，端口递增                   │
│     └─ 多机时: 每服务在自身主机上创建容器（远端 HostExecutor）    │
│  4. 发布包下载（download_url 非空的服务，wget + tar 解压）        │
│     └─ 多机时: 在各服务自身主机的容器内执行                       │
│  5. 依次在各服务容器中执行启动命令                                │
│     ├─ predictor: start_ctr_9n_predictor.sh（模板生成）           │
│     ├─ proxy: start_ctr_9n_proxy.sh（模板生成）                    │
│     ├─ featureserver: start_ctr_9n_featureserver.sh（模板生成）     │
│     ├─ remoteps-{0..N-1}: start_ctr_9n_remoteps-{idx}.sh（模板生成）│
│     └─ 其余服务: 配置的 startup_command                           │
│  6. 逐服务轮询 /brpc_metrics 就绪（多机时各服务探测自身主机）     │
│  7. 健康检查（benchmark 目标服务容器内 curl 127.0.0.1）           │
│  8. 执行 run_ctr_test.sh                                         │
│     ├─ SSH 凭据设置                                              │
│     ├─ pip 依赖兜底（grpcio/protobuf/grpcio-tools）              │
│     ├─ git clone 9n_model_proto                                  │
│     ├─ grpc_tools.protoc 编译 → /tmp/ctr_protos                  │
│     └─ python3 ctr_bench_test.py                                 │
│        ├─ acc: TFRecord → SequenceExample → gRPC → score diff    │
│        └─ perf: 计时请求 → QPS / 延迟                             │
│  9. 结果后处理（ctr_bench_postprocess.py）                       │
└─────────────────────────────────────────────────────────────────┘
```

## 4. 服务部署模块

### 4.1 generate_ctr_serv.py

核心函数：

| 函数 | 职责 |
| --- | --- |
| `get_allinone_services` | 解析 allinone 服务列表：可选服务过滤（enable_key）→ 分片展开（shard_count > 1 时生成 `{base}-{idx}` 条目，端口递增，startup_command 占位符替换）→ name/port 唯一性校验 |
| `get_ctr_benchmark_endpoint` | 按 `benchmark_target_service` 返回 (host, port)：多机时从 `resolve_ctr_service_hosts` 解析目标服务主机地址（支持分片名 `{target}-0` 回退 base_name 查映射）；单机回退 host_addr/127.0.0.1；精确匹配 → 分片回退（`{target}-0`）→ 回退 9n_predictor |
| `resolve_ctr_service_hosts` | 从 `deployment.instances` 解析服务-主机映射：role（predictor/proxy/featureserver/remoteps）经 `CTR_INSTANCE_ROLE_MAP` 映射到服务 base_name；同服务多实例值为逗号分隔主机列表；同主机去重；无 instances 时返回空 dict |
| `get_ctr_service_host` | 解析单个服务运行的主机地址（多实例取首个；单机返回空串表示本地） |
| `is_ctr_multi_host` | 判断是否多机部署（deployment.instances 中至少 2 个不同主机） |
| `generate_ctr_download_command` | 生成发布包下载命令：`wget` .tgz → `tar xzf` 解压到 service_home（接受 `output_file_path` 用于自动解析 home）；二进制已存在时跳过下载（幂等）；支持 http_proxy/https_proxy 代理设置；download_url 为空时返回空字符串 |
| `_resolve_service_home` | 服务 home 路径解析：① task YAML 顶层显式配置（ctr_home/proxy_home 等）非空 → 直接使用（向后兼容）；② allinone_services 条目 `home` 字段非空 → 直接使用（与 download_url 同级）；③ ctr_config.json 顶层默认值非空 → 直接使用（向后兼容）；④ 均空 → 自动解析为 `{path_mapping_in_container(output_file_path)}/{CTR_SERVICE_DEFAULT_DIRS[base_name]}`，解压产物落在 outputs 目录 |
| `resolve_ctr_image_name` | 按 hardware_type 从顶层 `gpu_image_name`/`cpu_image_name`/`npu_image_name` 解析镜像名（仅 9n_predictor 使用；其余服务始终取 `cpu_image_name`；服务级 image_name 非空时优先） |
| `generate_ctr_script` | 生成服务启动脚本（泛化版）：接受 `template_name`（默认 `ctr_predictor_template.sh`）、`params`（占位符字典）、`extensiable_param`（gflags 扩展参数）；占位符替换 + sed 注入扩展参数 + 写文件 chmod 755 |
| `_build_script_params` | 构建 predictor 模板参数：PORT（task YAML port > predictor 条目 port > 9010）/MODEL_PATH/MODEL_ID/CTR_HOME/HARDWARE_TYPE/GPU_MODEL_GFLAG/ENABLE_GE_INFER_ENGINE/VISIBLE_DEVICES/BIN_PATH（home + predictor_bins_path 拼接，predictor_bins_path 从 predictor 条目读取，默认空串时 BIN_PATH 即 home）/PREDICTOR_BINS_PATH |
| `_build_service_script_params` | 构建非 predictor 服务模板参数（按 base_name 分发）：所有服务含 PORT + SHARD_INDEX/SHARD_COUNT（从 svc 的 shard_index/shard_count 读取，供模板分片 gflags 使用）；9n_proxy 额外含 PROXY_HOME（`proxy_home`，默认空 → 自动解析为 `{outputs}/9n_proxy`）；9n_featureserver 额外含 FEATURESERVER_HOME（`featureserver_home`，默认空 → 自动解析为 `{outputs}/9n_featureserver`）；9n_remoteps 额外含 REMOTEPS_HOME（`remoteps_home`，默认空 → 自动解析为 `{outputs}/9n_remoteps`） |
| `generate_ctr_serv_commands` | 返回 `list[dict]`：遍历 allinone 服务，按启动方式优先级分发——`9n_predictor`（无 startup_command 时）走 predictor 模板、`script_template` 走指定模板（扩展参数从 `{base_name}_extensiable_param` 读取）、`startup_command` 直接使用；每项含 name/startup_cmd/download_cmd/port/ready_endpoint/image_name/host（多机时为服务所在主机，单机为空串）；gpus/shm_size 由 scheduler 直接从 svc dict 读取，不在本函数返回 |
| `check_ctr_serv_ready` | HTTP GET `/brpc_metrics`，返回 200 视为就绪 |
| `wait_ctr_serv_start` | 遍历所有启用服务，依次轮询各自端口的就绪探测端点；多机时每服务从 `resolve_ctr_service_hosts` 解析自身主机地址探测（而非统一 host_addr），全部就绪才返回 True |
| `update_gflag_file` / `update_dict_conf` | gflags 参数更新 / dict.conf 写入 + md5 校验文件（供单元测试和扩展使用） |

**分片展开规则**（`get_allinone_services` 内部）：

- `shard_count <= 1`：不展开，条目附带 `shard_index=0`/`shard_count=1`/`base_name`
- `shard_count > 1`：生成 N 个条目
  - `name`：`{base_name}-{idx}`（如 `9n_remoteps-0`）
  - `port`：`base_port + idx`（端口递增）
  - `startup_command`：`{shard_index}` → idx，`{shard_count}` → N
  - 展开后统一做 name/port 唯一性校验（分片端口范围与其他服务冲突时报错）
- 可选服务先过滤再展开：`optional=true` 且 `enable_key` 未开启时整体跳过

### 4.2 ctr_predictor_template.sh

启动脚本模板，执行流程：

1. **二进制检查**：验证 `{BIN_PATH}/bin/9n_predictor_server` 存在（BIN_PATH = ctr_home + predictor_bins_path，predictor_bins_path 默认空串时即 ctr_home）
2. **清理旧运行时目录**：`./logs`、`./jsf`、`./ducc_data`、core 文件
3. **生成 conf 配置**（heredoc 写入当前目录 `conf/`）：
   - `9n_predictor_server.gflags`：对齐生产 pred-fundscale-unified 典型配置（JSF/DUCC/限流/CUDA Graph/ONNX 推理等），JSF 别名加 `-test` 后缀，单机场景 `--enable_vvm=false`（allinone 部署 remoteps 时可通过 `9n_predictor_extensiable_param` 覆盖为 `true`）
   - `processor_set.conf` / `processor.conf`：GeneralInference + TFModelProcessor
   - `jsf-consumer.xml`：JSF 日志和注册中心配置
4. **扩展参数注入**：`9n_predictor_extensiable_param` 通过 sed 原地更新或追加到 gflags 文件
5. **模型注册 dict.conf**：自动探测模型数据目录（4 级回退逻辑），写入 `{"id", "path", "update_interval": -1}` JSON 数组 + md5 校验文件
6. **环境设置**：按 `hardware_type` 分支——GPU 导出 `LD_LIBRARY_PATH`（CUDA 12.8 + TensorRT 11.2.1.2）和 `CUDA_VISIBLE_DEVICES`；NPU source Ascend toolkit 并设置 `ASCEND_RT_VISIBLE_DEVICES`；CPU 无设备环境变量
7. **后台启动**：`nohup` 启动二进制，PID 写入 `./logs/9n_predictor_server.pid`，sleep 2 后检查进程是否立即退出

模板占位符：`{PORT}`、`{MODEL_PATH}`、`{MODEL_ID}`、`{CTR_HOME}`、`{HARDWARE_TYPE}`、
`{GPU_MODEL_GFLAG}`、`{ENABLE_GE_INFER_ENGINE}`、`{VISIBLE_DEVICES}`、`{BIN_PATH}`、`$CTR_EXTENSIABLE_GFLAGS`。

### 4.2b ctr_proxy_template.sh

9n_proxy 启动脚本模板，结构对齐 predictor 模板但更简单（无编译、无模型注册、无硬件分支）：

1. **二进制检查**：验证 `{PROXY_HOME}/bin/9n_proxy` 存在
2. **清理旧运行时目录**：`./logs`、`./jsf`、`./conf`
3. **生成 conf/9n_proxy.gflags**（heredoc）：对齐生产 proxy-fundscale-unified 典型配置——
   - env：`--server_cluster=ht`、`--server_env=test`
   - server：`--port={PORT}`、线程池/并发/超时
   - DUCC/UCC 配置管理：`--enable_ucc=true` + ducc_application/namespace/config
   - JSF：`--jsf_alias=proxy-fundscale-unirank-ht-test`（proxy 自身注册别名，带 -test 后缀不与生产冲突）
   - 限流/超时/重试：`--permits_percentage`、`--total_timeout_ms`、`--max_retry`
   - 日志：`--log_dir=./logs`（容器内相对路径，非生产 `/export/Logs`）
   - brpc bvar 监控：`--bvar_monitor_window_size` 等
4. **生成 conf/jsf-consumer.xml**：JSF 日志和注册中心配置（对齐 predictor 模板）
5. **扩展参数注入**：`9n_proxy_extensiable_param` 通过 sed 原地更新或追加到 gflags 文件
6. **后台启动**：`nohup` 启动二进制（`--flagfile` 指向 gflags），PID 写入 `./logs/9n_proxy.pid`，sleep 2 后检查进程是否立即退出

模板占位符：`{PORT}`、`{PROXY_HOME}`、`$CTR_EXTENSIABLE_GFLAGS`。

**扩展参数隔离**：predictor 使用 `9n_predictor_extensiable_param`，proxy 使用
`9n_proxy_extensiable_param`。两套参数独立注入各自 gflags 文件，避免 predictor 的
JSF 别名（`pred-fundscale-unirank-ht-8layer-v6-2-test`）误覆盖 proxy 的
`--jsf_alias`。

### 4.2c ctr_featureserver_template.sh

9n_feature_server 启动脚本模板，结构对齐 proxy 模板（无编译、无模型注册、无硬件分支）：

1. **二进制检查**：验证 `{FEATURESERVER_HOME}/bin/9n_feature_server` 存在
2. **清理旧运行时目录**：`./logs`、`./jsf`、`./conf`
3. **生成 conf/9n_feature_server.gflags**（heredoc）：对齐生产 fs-fundscale-unified 典型配置——
   - glog：`-log_dir=./logs`（容器内相对路径，非生产 `/export/Logs`）
   - 服务配置：`--fs_config_path=./conf/fs_config.json`、`--onefg_dynamic_lib_path=./lib/libfg.so`
   - JSF：`--jsf_appid=1724387`、`--jsf_appname=jdos_fs-fundscale-unified`；
     user/item service 别名指向生产 golden_process（只读消费方）
   - `--platform=fs-fundscale-unirank-combo-ht-test`（featureserver 自身注册别名，带 -test 后缀不与生产冲突）
   - DUCC/UCC：`--enable_ucc=true` + ducc_application/namespace/config
   - 特征配置：`--enable_fs_hot_update=true`（本地 fs_config 优先于 DUCC）、
     `--onefs_conf_ucc_key=onefs_config`
   - 容错：`--tolerable_item_query_failed_shards=1`（防 item-service 偶发超时）
   - brpc bvar 监控
4. **生成 conf/jsf-consumer.xml**：JSF 日志和注册中心配置（对齐 predictor/proxy 模板）
5. **生成 conf/fs_config.json 占位**：空 JSON `{}`，内容由 DUCC 或本地热更新填充；
   容器内已有则跳过
6. **扩展参数注入**：`9n_featureserver_extensiable_param` 通过 sed 原地更新或追加
7. **后台启动**：`nohup` 启动二进制（`--flagfile`），PID 写入 `./logs/9n_feature_server.pid`，
   sleep 2 后检查进程是否立即退出

模板占位符：`{PORT}`、`{FEATURESERVER_HOME}`、`$CTR_EXTENSIABLE_GFLAGS`。

### 4.2d ctr_remoteps_template.sh

9n_remoteps 启动脚本模板，结构对齐 proxy/featureserver 模板，额外支持分片参数：

1. **二进制检查**：验证 `{REMOTEPS_HOME}/bin/9n_remoteps` 存在
2. **运行时目录隔离**：进入 `./9n_remoteps-{SHARD_INDEX}`（带分片索引，确保多分片
   部署时各分片 gflags 隔离——各分片 ps_id 不同，不能共用同一 gflags 文件），
   清理旧 `./logs`、`./jsf`、`./conf`
3. **生成 conf/9n_remoteps.gflags**（heredoc）：对齐生产 ps-fundscale-unified 典型配置——
   - glog：`-log_dir=./logs`
   - 分片参数（核心）：`-ps_id={SHARD_INDEX}`、`-ps_count={SHARD_COUNT}`
     - `shard_count=1` 时：`ps_id=0, ps_count=1`（单分片即完整 PS）
     - `shard_count=N` 时：每分片 `ps_id=idx, ps_count=N`
   - JSF：`-jsf_iface=com.jd.NineNService.Predictor`、`--jsf_appname=xtask-ctr-test-remoteps`
   - `-platform={PS_JSF_PREFIX}`（remoteps 二进制根据 `-ps_id`/`-ps_count` 自动追加 `-{SHARD_INDEX}-{SHARD_COUNT}`，最终注册别名 `{PS_JSF_PREFIX}-{SHARD_INDEX}-{SHARD_COUNT}`，与 predictor dict.conf 中 ps_jsf_prefix 拼接的发现别名一致，PS_JSF_PREFIX 从 9n_remoteps_extensiable_param 解析，predictor dict.conf 反向读取同值；remoteps 部署时强制 test 标识：解析值不含 `-test`/`_test` 自动追加 `-test`，防止注册别名与生产 PS 冲突，localps 模式不强制）
   - compass 监控：`-compass_writer=true`、`-compass_file_suffix=ps_compass`
   - version manager：`-version_manager_conf_path=./conf/version_manager.conf`
   - jimdb：`-jimdb_space_id=28531`、`-jimdb_token=3451446873081173308`、`-jimdb_cfs_url=cfs.jim.jd.local`
     （默认预发 space，与生产 15181 物理隔离；需连生产时通过 `9n_remoteps_extensiable_param` 覆盖）
   - `--business_domain=pred-fundscale-unified@test@0`（测试占位值，redis key 前缀；
     需与 predictor 的 business_domain 保持一致）
   - `--ps_multi_model=true`、`--ps_unique_key=true`、`--ps_timeout_ms=20`
4. **生成 conf/jsf-consumer.xml**：JSF 日志 + `<jsf:registry index="i.jsf.jd.com"/>`
   注册中心配置（remoteps 作为 PS provider 注册，predictor 作为 consumer 发现）
5. **生成 conf/version_manager.conf**：JSON 数组格式，含 id/updateInterval/path/cfsPath/dataClassName
   （camelCase，protobuf JSON 映射；path/cfsPath 直接写入 model_path，LocalVersionManager 自行扫描）
6. **扩展参数注入**：`9n_remoteps_extensiable_param` 通过 sed 原地更新或追加
7. **后台启动**：`nohup` 启动二进制（`--flagfile` 指向生成的 gflags），PID 写入
   `./logs/9n_remoteps.pid`，sleep 2 后检查进程是否立即退出；已在 RUNTIME_DIR 中，
   不再 cd REMOTEPS_HOME（否则二进制会读发布包预置 conf 而非生成的 conf）

模板占位符：`{PORT}`、`{REMOTEPS_HOME}`、`{SHARD_INDEX}`、`{SHARD_COUNT}`、`$CTR_EXTENSIABLE_GFLAGS`。

**分片参数流转**：`get_allinone_services` 分片展开后 svc 携带 `shard_index`/`shard_count` →
`_build_service_script_params` 转为 `SHARD_INDEX`/`SHARD_COUNT` 大写占位符参数 →
`generate_ctr_script` 替换模板中的 `{SHARD_INDEX}`/`{SHARD_COUNT}` →
每个分片生成独立的 `start_ctr_9n_remoteps-{idx}.sh`，gflags 中 `ps_id`/`ps_count` 各不相同。

### 4.3 scheduler.py CTR 分发

| 位置 | 职责 |
| --- | --- |
| `_prepare_ctr_allinone_containers` | 为 allinone 每个服务创建独立容器：构建服务专属 engine_config（镜像/GPU/shm/端口）→ ContainerConfig + ContainerManager → 拉取镜像 → 创建/启动容器 → wait_for_container；容器命名 `{base_name}-{service_name}-{timestamp}`；predictor 同时存入 `state["container_config"]/["container_manager"]` 作为主容器；所有容器存入 `state["ctr_allinone_containers"]`（每项含 host 字段）。多机部署时：先 `sync_workspace_to_hosts` 将 workspace 同步到所有远端主机；每服务从 `resolve_ctr_service_hosts` 解析 svc_host，非本地时通过 `create_host_executor(svc_host)` 创建远端 executor 注入 ContainerManager，在远端主机上创建容器 |
| `_start_ctr_allinone_services` | 依次在各服务容器中执行启动命令（predictor 走模板脚本，其余走 startup_command）→ sleep serving_wait_time → `wait_ctr_serv_start` 逐服务就绪（多机时每服务探测自身主机）→ 健康检查（在 benchmark 目标服务自己的容器中 `curl 127.0.0.1:{port}/brpc_metrics`，避免跨机网络问题；优先 target_entry，回退 main container） |
| `_prepare_single_host_client_container` | CTR 分流：`engine_type == "ctr"` 时调用 `_prepare_ctr_allinone_containers` |
| `_start_and_wait_service` | CTR 分流：CTR 恒走 allinone 路径，`state["ctr_allinone_containers"]` 缺失时 fail，否则调用 `_start_ctr_allinone_services` |
| 下载阶段 | `_prepare_runtime_dependencies`：遍历 allinone 服务，`download_url` 非空时在对应容器执行 `generate_ctr_download_command`（wget + tar 解压，超时 600 秒），下载失败即 fail；多机时在各服务自身主机的容器内执行（日志标注 `on host {svc_host}`） |
| 容器配置生成 | 每个服务的 `--gpus`/`--shm-size` 由 `_prepare_ctr_allinone_containers` 从服务级 svc dict 读取并覆盖 engine_config（顶层不再配置 gpus/shm_size）；`--security-opt seccomp=unconfined` 顶层配置对所有容器生效；`--network host`、`--privileged`；SSH 凭据挂载 `~/.ssh → /mnt/host-ssh:ro`（供 benchmark 客户端 git clone 9n_model_proto）；环境变量 `TERM=xterm`；镜像由 `get_allinone_services` 解析：9n_predictor 按 hardware_type 从顶层 `gpu_image_name`/`cpu_image_name`/`npu_image_name` 选择，其余服务（proxy/featureserver/remoteps）始终取 `cpu_image_name`（服务级 image_name 非空时优先）；`svc.hw_type` 标记服务级硬件类型，scheduler 据此决定是否挂载 NPU 设备（非 predictor 服务恒为 cpu，不挂载） |
| benchmark 分发 | `benchmark_type == "ctr_bench"` → `generate_ctr_bench_script` |
| `_cleanup_scheduler` | CTR 清理：遍历 `state["ctr_allinone_containers"]` 中所有容器依次停止删除 |
| 结果处理 | `result_postprocess` / `acc_result_postprocess` → `ctr_bench_post_process` / `ctr_bench_acc_post_process` |

## 5. 基准测试模块

### 5.1 generate_ctr_bench_script.py

生成器入口 `generate_ctr_bench_script` 执行三步：

1. **`_copy_proto_files`**：将 `protos/` 下 6 个内联 proto 复制到输出目录 `protos/` 子目录
2. **`_build_ctr_bench_python_script`**：读取 `templates/ctr_bench_test.py.template`，替换占位符：
   - `__OUTPUT_DIR__` / `__MODEL_PATH__` / `__MODEL_ID__` / `__HOST_ADDR__` / `__PORT__`
   - `__REQUEST_COUNT__` / `__BATCH_SIZE__`（精度）
   - `__PERF_REQUEST_COUNT__` / `__PERF_BATCH_SIZE__`（性能）
   - `__MAIN_BODY__`：按 `metrics` 列表生成 `if __name__` 入口（acc 先跑，失败即退出；perf 后跑）
3. **`_build_shell_script`**：生成 `run_ctr_test.sh` 包装脚本

参数提取 `_get_ctr_bench_params` 从 `task_config` 读取 `benchmark.acc` / `benchmark.perf`
子配置，`host_addr` 为 `0.0.0.0` 时自动改为 `127.0.0.1`。host/port 通过
`get_ctr_benchmark_endpoint` 获取：按 `benchmark_target_service`（默认 `9n_predictor`，
可配 `9n_proxy`）从 allinone 服务列表中查找对应端口，分片目标回退到首个分片。

### 5.2 run_ctr_test.sh 执行流程

```text
set -e                          # Python 异常退出时 shell 退出码非 0
├─ 1. SSH 凭据设置               # /mnt/host-ssh → /root/.ssh（chown/chmod 修正权限）
│                                # export GIT_SSH_COMMAND（绕过主机密钥验证）
├─ 2. pip 依赖兜底               # python_exec -m pip 确保 grpcio / protobuf /
│                                # grpcio-tools 装到同一 Python（避免 pip 与
│                                # python3 指向不同解释器导致 ModuleNotFoundError）
├─ 3. git clone 9n_model_proto   # git@coding.jd.com:9n_infer/9n_model_proto.git
│                                # --depth 1，已存在则跳过，目标 /tmp/9n_model_proto
├─ 4. protoc 编译 → /tmp/ctr_protos
│   ├─ 4a. 9n_model_proto        # find model_proto_9n -name '*.proto' | grpc_tools.protoc
│   │                            #   --python_out --grpc_python_out
│   └─ 4b. 内联 proto            # tf_sequence_example + aipaas_proto/*（--python_out）
├─ 5. 执行基准测试               # export CTR_PROTO_ROOT=/tmp/ctr_protos
│                                # python3 ctr_bench_test.py
└─ 完成
```

### 5.3 ctr_bench_test.py.template

模板内联了 ctr-regression-test 的全部业务逻辑，按功能分区：

| 区块 | 内联来源 | 职责 |
| --- | --- | --- |
| `resolve_data_paths` | — | 定位测试数据：model_path 直接含 tensor_stream.conf 时取父目录为版本目录；否则找唯一数字版本子目录 |
| `iter_tfrecord` / `iter_sequence_examples` | — | 纯 Python TFRecord 读取（struct 解包 `uint64 length + uint32 crc + data + uint32 crc`），支持 repeat/take，不依赖 tensorflow |
| `PredictorClient` | client/predictor_client.py | gRPC 客户端：`grpc.insecure_channel` + `PredictorServiceStub.PredictV1` |
| `SequenceExampleClient` | request/predictor_raw_tensor_from_sequence_example.py | 核心请求构造：parse_feature_spec_file / parse_tensor_stream_file / copy_dense_feature / copy_ragged_feature（rank 1/2）/ do_context_part_transform / do_feature_lists_part_transform / do_request |
| `parse_pbtxt` | utils/format_transformer.py | text_format 解析 local_scores_tensor.pbtxt → MessageToDict |
| `extract_*_scores_*` | utils/ | 从 pbtxt dict 提取 local 分数、从 `rt_{name}` 文件提取 real 分数 |
| `check_score` / `is_accept_diff` | utils/score_diff.py | 分数 diff 按 1e-6 ~ 1e-1 六档分桶统计百分比；accept_diff 要求所有 diff < 1e-5 |
| `run_acc_test` | — | 精度测试入口：读 TFRecord → 构造请求 → gRPC 发送 → 对比 local_scores → 写 `ctr_acc_result.json` |
| `run_perf_test` | — | 性能测试入口：计时发送 total_count 个请求 → 计算 QPS / avg_latency → 写 `ctr_perf_result.json` |

**精度测试数据文件**（均从 model_path 自动定位）：

| 文件 | 路径 | 用途 |
| --- | --- | --- |
| TFRecord | `{tf_models_dir}/assets.extra/tf_serving_warmup_requests.tfr` | 请求样本源 |
| tensor_stream.conf | `{tf_models_dir}/tensor_stream.conf` | slot → common/item 分类 + tensor 类型 |
| local_scores_tensor.pbtxt | `{tf_models_dir}/assets.extra/local_scores_tensor.pbtxt` | 基准分数 |
| feature_spec.json | `{version_dir}/feature_spec.json` | feature name → slot id 映射 |

### 5.4 ctr_bench_postprocess.py

| 函数 | 输入 | 输出 |
| --- | --- | --- |
| `ctr_bench_post_process` | `ctr_perf_result.json` | `{benchmark_type, total_requests, elapsed_seconds, qps, avg_latency_ms}` |
| `ctr_bench_acc_post_process` | `ctr_acc_result.json` | `{benchmark_type, accept_diff, name2diff}` |
| `check_score` | local/real 分数 dict + tensor 名列表 | 各 tensor 的 diff 分桶百分比 |
| `is_accept_diff` | check_score 结果 | bool：所有 diff < 1e-5 |

`check_score` / `is_accept_diff` 在模板和后处理模块中各有一份实现（前者容器内运行写结果，
后者宿主机运行做后处理校验），逻辑完全一致，便于独立单元测试。

## 6. proto 依赖

### 6.1 依赖来源

| proto | 来源 | 获取方式 |
| --- | --- | --- |
| 9n_model_proto（tensor/types、feature_sample/model_input_feature、feature_sample/raw_tensor_feature、one_predictor/predictor、one_predictor/predictor_service 等） | 9n_infer 团队 | 容器内 `git clone --depth 1 git@coding.jd.com:9n_infer/9n_model_proto.git` |
| TF SequenceExample | TensorFlow | 内联 `protos/tf_sequence_example.proto` |
| aipaas PredictResult（types/tensor_shape/resource_handler/tensor/predict_result） | aipaas | 内联 `protos/aipaas_proto/*.proto` |

### 6.2 编译后 import 路径

所有 pb2 编译到 `/tmp/ctr_protos`（由 `CTR_PROTO_ROOT` 环境变量指定），模板脚本通过
`sys.path.insert(0, CTR_PROTO_ROOT)` 导入：

| import | 编译来源 |
| --- | --- |
| `model_proto_9n.tensor.types_pb2` 等 | 9n_model_proto 仓库 `model_proto_9n/` 子目录 |
| `aipaas_proto.predict_result_pb2` | 内联 `protos/aipaas_proto/predict_result.proto` |
| `tf_sequence_example_pb2` | 内联 `protos/tf_sequence_example.proto`（顶层） |

## 7. 关键设计决策

### 7.1 自包含方案（不依赖 ctr-regression-test）

**问题**：ctr-regression-test 是内部测试仓库，不适合挂载到容器或要求用户提前 clone。

**方案**：将业务逻辑内联到模板，proto 分两类处理——9n_model_proto 通过 git clone 获取
（用户明确允许），aipaas / TF proto 内联到 `protos/` 目录。容器内 protoc 编译统一生成 pb2。

### 7.2 纯 Python TFRecord 读取（去 tensorflow 依赖）

**问题**：CTR 镜像无 tensorflow，`tf.data.TFRecordDataset` 不可用。

**方案**：`iter_tfrecord` 用 `struct.unpack('<Q', header)` 解析 TFRecord 二进制格式
（`uint64 length + uint32 crc + data + uint32 crc`），跳过 CRC 校验。`iter_sequence_examples`
对齐 `dataset.repeat(10).take(total_count)` 语义。

### 7.3 安装包下载幂等设计（替代容器内编译）

**问题**：原方案在容器内 bazel 编译 30+ 分钟，依赖 SSH 凭据/gitconfig/编译缓存，
环境敏感且耗时不可控。

**方案**：改为下载预编译发布包——`generate_ctr_download_command` 生成
`wget -O /tmp/{base_name}_release.tgz {download_url} && tar xzf` 命令，解压到
service_home（扁平结构，bin/ 直接在其下）。幂等设计：二进制已存在时跳过下载，
避免重复拉取。`download_url` 为空时返回空字符串（镜像预置二进制的场景）。
支持 http_proxy/https_proxy 代理设置（内网 OSS 场景）。

### 7.4 nohup 后台启动 + brpc_metrics 就绪检测

**问题**：scheduler 的 `exec_in_container` 同步执行启动脚本，若二进制前台运行将永久阻塞。

**方案**：启动脚本用 `nohup` 后台运行二进制（PID 写入 `./logs/9n_predictor_server.pid`），
脚本立即退出；scheduler 通过轮询 HTTP `/brpc_metrics` 返回 200 检测就绪。启动脚本 sleep 2
后检查进程是否立即退出（配置错误/端口占用），失败时打印日志尾部。

### 7.5 enable_vvm 默认关闭，allinone remoteps 部署时覆盖

**问题**：生产环境为多机 PS+VM 架构（`--enable_vvm=true`），单机无 PS 场景开启会导致
启动失败。但 allinone 部署 remoteps 后，同宿主机已有 PS，`enable_vvm=true` 是合法配置。

**方案**：gflags heredoc 中默认 `--enable_vvm=false`（remoteps 可选、默认不部署时的
安全值）；allinone 部署 remoteps 时通过 `9n_predictor_extensiable_param` 覆盖为 `true`。
dict.conf 模型注册项加 `"update_interval": -1` 禁用热更新。所有模板 JSF 别名默认加
`-test` 后缀（如 `pred-fundscale-unirank-ht-8layer-v6-2-test`），避免注册到生产别名。

### 7.6 SSH 凭据中转目录方案

**问题**：benchmark 客户端 git clone 9n_model_proto 需要 SSH 凭据。直接挂载
`~/.ssh → /root/.ssh` 会因宿主文件属主非 root 导致 OpenSSH 报 "Bad owner or permissions"。

**方案**：挂载到中转目录 `/mnt/host-ssh:ro`，脚本内 `cp -a` 复制到 `/root/.ssh` 后
`chown -R root:root` + `chmod 700/600` 修正权限。`GIT_SSH_COMMAND` 设置
`StrictHostKeyChecking=no` 绕过主机密钥验证。

### 7.7 allinone 多容器部署（predictor 主容器兼容方案）

**问题**：CTR 生产架构由 predictor / proxy / featureserver / remoteps 多个服务组成，
单容器无法模拟完整链路；但现有 SSH 挂载/模型挂载/GPU 推断逻辑均围绕单容器设计。

**方案**：predictor 作为主容器，同时存入 `state["container_config"]` /
`state["container_manager"]`，兼容现有健康检查执行点。其余服务各建独立容器，
存入 `state["ctr_allinone_containers"]`。启动命令 `generate_ctr_serv_commands` 返回
`list[dict]`，调度层按服务名映射到对应容器执行。清理阶段遍历所有容器。

### 7.8 分片展开在服务列表解析层统一完成

**问题**：9n_remoteps 需要按分片数部署多个实例，若在调度层、命令生成层、就绪检测层
各自处理分片，会引入多处分支逻辑。

**方案**：分片展开统一在 `get_allinone_services()` 中完成——`shard_count > 1` 时生成
N 个条目（name 加 `-{idx}` 后缀、端口递增、startup_command 占位符替换）。展开后的列表
对所有下游（容器创建、命令生成、就绪检测、benchmark 端点）透明，调度层无需感知分片。
唯一性校验在展开后执行，分片端口范围与其他服务冲突时提前报错。

### 7.9 模板脚本体系 + 扩展参数按服务隔离

**问题**：9n_proxy、9n_feature_server、9n_remoteps 都是 C++ 二进制，需要 gflags 配置文件
才能启动（与 predictor 同为 brpc/gflags 架构）。若用静态 `startup_command`，gflags 内容
不可配置；若复用 predictor 的 `9n_predictor_extensiable_param`，predictor 的 JSF 别名
（`pred-fundscale-unirank-ht-8layer-v6-2-test`）会通过 sed 覆盖 proxy 的 `--jsf_alias`
（`proxy-fundscale-unirank-ht-test`）、featureserver 的 `--platform`
（`fs-fundscale-unirank-combo-ht-test`）或 remoteps 的 `-platform`
（`{PS_JSF_PREFIX}`，二进制自动追加 `-{SHARD_INDEX}-{SHARD_COUNT}`），导致服务注册错误。

**方案**：
1. 为每个模板服务创建独立模板：`ctr_proxy_template.sh`（proxy-fundscale-unified 典型配置）、
   `ctr_featureserver_template.sh`（fs-fundscale-unified 典型配置）、
   `ctr_remoteps_template.sh`（ps-fundscale-unified 典型配置），gflags heredoc 对齐
   生产配置，JSF 别名默认加 `-test` 后缀
2. `generate_ctr_script` 泛化为接受 `template_name`/`params`/`extensiable_param`，
   predictor 调用走默认参数（自动从 `9n_predictor_extensiable_param` 读取）
3. 扩展参数按服务隔离：predictor 读 `9n_predictor_extensiable_param`，proxy 读
   `9n_proxy_extensiable_param`，featureserver 读 `9n_featureserver_extensiable_param`，
   remoteps 读 `9n_remoteps_extensiable_param`，互不干扰
4. `_build_service_script_params` 按服务 base_name 分发占位符参数（proxy 额外含
   `PROXY_HOME`，featureserver 额外含 `FEATURESERVER_HOME`，remoteps 额外含
   `REMOTEPS_HOME`），所有服务统一含 `SHARD_INDEX`/`SHARD_COUNT`（从 svc 分片展开
   结果读取），后续新增模板服务只需在此函数追加分支
5. remoteps 分片 gflags（`-ps_id`/`-ps_count`）通过模板占位符 `{SHARD_INDEX}`/
   `{SHARD_COUNT}` 自动替换，与 `get_allinone_services` 的分片展开机制无缝衔接

### 7.10 CTR 多机自管（不走 xLLM ranktable/HCCL 路径）

**问题**：CTR 生产架构为 PS+VM 多机部署，需要将 predictor/proxy/featureserver/remoteps
分布到不同主机。xTask 已有 xLLM 多机路径（ServiceLaunchPlan/ranktable/HCCL），但 CTR
服务间无集合通信需求，ranktable/HCCL 完全不适用。

**方案**：CTR 自管多机，与 xLLM 多机路径完全隔离：
1. `engine_type == "ctr"` 时 scheduler 强制 `multi_host=False`，不进入 xLLM 多机分支
2. 服务-主机映射由 `deployment.instances` 中的 `role` 字段指定，经
   `CTR_INSTANCE_ROLE_MAP`（predictor→9n_predictor 等）映射到服务 base_name；
   同服务多实例（分布式分片）值为逗号分隔主机列表
3. `resolve_ctr_service_hosts()` 统一解析映射，下游（命令生成 host 字段、benchmark
   端点、就绪探测）从该函数获取各服务主机地址
4. 容器多主机化：`_prepare_ctr_allinone_containers` 先 `sync_workspace_to_hosts`
   同步 workspace 到远端，再为每服务通过 `create_host_executor(svc_host)` 创建远端
   executor 注入 ContainerManager，在远端主机上创建容器
5. 健康检查在 benchmark 目标服务自己的容器内 `curl 127.0.0.1:{port}/brpc_metrics`，
   避免跨机网络问题影响探测结果

## 8. 测试覆盖

| 测试文件 | 覆盖范围 |
| --- | --- |
| `tests/unit_test/test_ctr_bench.py` | 脚本生成、占位符替换、proto 复制、shell 流程（clone/protoc/SSH/pip/proto_root）、模板业务逻辑完整性、import 路径、benchmark_target_service 端口切换 |
| `tests/unit_test/test_ctr_serv.py` | 下载命令生成、gflags 更新、dict.conf 写入、就绪检测、启动脚本生成、扩展参数注入、allinone 服务解析（可选过滤/分片展开/端口递增/占位符替换/唯一性校验）、benchmark 端点选择（含分片回退）、多服务命令生成（含分片）、多服务就绪检测、多机部署（resolve_ctr_service_hosts role 映射/多实例累积/去重/无效条目忽略、get_ctr_service_host、is_ctr_multi_host、benchmark 端点多机解析/分片名回退、wait 按服务探测自身主机、commands host 字段） |
| `tests/unit_test/test_task_scheduler.py` | CTR 容器配置（predictor 按硬件类型选镜像、其余服务 CPU 镜像）、allinone 多容器创建、benchmark 分发、下载阶段集成 |
| `tests/unit_test/test_execution_workflow.py` | CTR 工作流端到端（含 allinone 分流） |
| `tests/unit_test/test_container_manager.py` | 容器创建、exec_in_container、路径映射 |

运行方式：

```bash
python3.11 -m pytest tests/unit_test/test_ctr_bench.py tests/unit_test/test_ctr_serv.py tests/unit_test/test_task_scheduler.py tests/unit_test/test_execution_workflow.py -v
```