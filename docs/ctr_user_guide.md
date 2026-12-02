# CTR (9n_predictor) 用户使用文档

本文面向 xTask 使用者，介绍如何编写 CTR 引擎的基准测试 YAML 并运行。
实现细节见 [ctr_engine_implementation.md](ctr_engine_implementation.md)。

## 1. 前置条件

### 1.1 镜像

CTR allinone 部署以独立容器运行多个服务，默认在同一宿主机上，也可通过
`deployment.instances` 将服务分布到多台主机（见 3.5 多机部署）。**仅 9n_predictor
按 `hardware_type` 从顶层 `gpu_image_name` / `cpu_image_name` / `npu_image_name`
选择镜像**（predictor 是唯一依赖宿主机 NPU/GPU 运行时的服务）；**其余服务
（9n_proxy / 9n_featureserver / 9n_remoteps）始终使用 `cpu_image_name`**，
不依赖硬件运行时（9n_featureserver 默认使用独立镜像，见下表）：

| 服务 | 镜像 | 端口 | 说明 |
| --- | --- | --- | --- |
| 9n_predictor | 按 `hardware_type` 从 `gpu_image_name` / `cpu_image_name` / `npu_image_name` 选择 | 9010 | 主容器，唯一依赖宿主机硬件的服务 |
| 9n_proxy | 始终 `cpu_image_name` | 9110 | 代理服务，模板脚本启动（gflags heredoc） |
| 9n_featureserver | 默认独立镜像（`ctr_config.json` 中显式 `image_name` 覆盖） | 22690 | 特征服务，模板脚本启动（gflags heredoc）；libfg.so 依赖 OpenSSL 1.0.2（libssl.so.10），需 CentOS 7 基底镜像 |
| 9n_remoteps | 始终 `cpu_image_name` | 8010 | 可选，远程 PS（支持分片部署，模板脚本启动） |

各服务的 `image_name` 在 `config/ctr_config.json` 中默认留空：9n_predictor 由代码按
`hardware_type` 从顶层 `gpu_image_name` / `cpu_image_name` / `npu_image_name` 解析，
其余服务由代码取 `cpu_image_name`；某服务需要独立镜像时，可在 `allinone_services`
数组中为该服务显式设置 `image_name` 覆盖（task YAML 同理）。

### 1.2 9n-predictor 发布包

容器内需有 9n-predictor 发布包。xTask 不再支持容器内编译，改为下载安装包：各服务
`download_url` 非空时，`_prepare_runtime_dependencies` 阶段在对应容器内下载 `.tgz`
并解压，二进制位于 `{service_home}/bin/` 下（如 `9n_predictor_server`）。

**服务 home 路径解析优先级**（`_resolve_service_home`）：
1. task YAML 顶层显式配置非空 → 直接使用（如 `ctr_home: /opt/9n-predictor`，向后兼容）
2. allinone_services 条目的 `home` 字段非空 → 直接使用（与 `download_url` 同级配置）
3. 均空 → 自动解析为 `{任务输出目录}/{服务默认目录}`（如 `{outputs}/9n_predictor`），
   解压产物落在 outputs 目录中，便于多机场景统一管理

默认目录映射（home 与 RUNTIME_DIR 同名，统一下划线）：
`9n_predictor→9n_predictor`、`9n_proxy→9n_proxy`、
`9n_featureserver→9n_featureserver`、`9n_remoteps→9n_remoteps`。
发布包解压目录即运行时目录，启动脚本 cd 进入后 conf/logs 在其下生成
（脚本 rm -rf ./conf 清理解压包自带 conf 后重新生成全部配置，不影响运行）。

`predictor_bins_path` 配置在 9n_predictor 条目内，默认为空（bin/ 直接在 home 下），
如发布包结构不同可显式指定子目录。

### 1.3 模型数据

`model_path` 指向模型目录，需包含以下测试数据文件：

| 文件 | 相对路径 | 说明 |
| --- | --- | --- |
| TFRecord 样本 | `{tf_models}/assets.extra/tf_serving_warmup_requests.tfr` | 请求样本源（SequenceExample 格式） |
| tensor_stream 配置 | `{tf_models}/tensor_stream.conf` | slot 分类（common/item）和 tensor 类型 |
| 基准分数 | `{tf_models}/assets.extra/local_scores_tensor.pbtxt` | 精度对比的 local_scores |
| feature spec | `{version_dir}/feature_spec.json` | feature name → slot id 映射 |

`model_path` 支持两种布局：
- 直接指向 `tf_models` 目录（含 `tensor_stream.conf`），如示例 YAML
- 指向模型根目录（含唯一数字版本子目录，`tf_models` 在其下）

### 1.4 SSH 凭据

benchmark 客户端生成测试脚本时需要 `git clone` 9n_model_proto 仓库。xTask 自动将宿主机
`~/.ssh` 挂载到容器 `/mnt/host-ssh`（只读），供 git clone 使用。
确保宿主机 `~/.ssh` 中有可访问 `git@coding.jd.com` 的密钥。

## 2. 快速开始

最小可运行的 YAML（精度 + 性能）：

```yaml
# tests/e2e/ctr/twin_cross_ctr_acc_perf.yaml（命名规范见 3.0 节）
case_name: twin_cross_ctr_acc_perf
engine_type: ctr                    # 必须为 ctr
model_path: /mnt/cfs/ctr-regression-test/ctr-unit-test/models/twin-cross-120g-model-v3-ol/20261027124220181/tf_models
served_model_name: twin-cross-120g-model-v3-ol
port: 8010                          # gRPC 服务端口
hardware_type: gpu                  # gpu(-g 1) / npu(-g 0+GE引擎) / cpu(-g 0)
device_ids: [0]                     # 可见 GPU 设备
metrics: [acc, perf]                # 跑精度 + 性能
serving_wait_time: 10
serving_ready_timeout: 601
benchmark:
  benchmark_type: ctr_bench         # 必须为 ctr_bench
  acc:
    request_count: 100
    batch_size: 1
  perf:
    request_count: 1000
    batch_size: 1
    concurrency: 1
# JSF 别名模板已加 -test 后缀，无需额外覆盖；
# 如需自定义别名或覆盖其他 gflags，使用 9n_predictor_extensiable_param
```

运行：

```bash
python3.11 main.py --task_file tests/e2e/ctr/twin_cross_ctr_acc_perf.yaml
```

## 3. YAML 配置详解

### 3.0 用例命名规范

task YAML 文件名建议遵循以下格式，便于按模型、评测方式、部署模式检索：

```
{模型类别}_{引擎}_{评测方式}_{部署模式}.yaml
```

| 段 | 说明 | 示例 |
| --- | --- | --- |
| 模型类别 | 模型系列/形态简写 | `unirank`、`twin_cross`、`deepfm` |
| 引擎 | 固定 `ctr` | `ctr` |
| 评测方式 | `acc` / `perf` / `replay` / `acc_perf` 等组合 | `replay`、`acc_perf` |
| 部署模式 | `allinone`（全量服务）/ `localps`（仅推理，连本地 PS）等 | `localps` |

示例：
- `twin_cross_ctr_acc_perf.yaml` — twin-cross 模型，精度 + 性能，默认全量部署

`case_name` 建议与文件名（去 `.yaml`）保持一致。

### 3.1 顶层字段

| 字段 | 必填 | 说明 |
| --- | --- | --- |
| `case_name` | 是 | 用例唯一名字，建议与文件名相同 |
| `engine_type` | 是 | 固定写 `ctr` |
| `model_path` | 是 | 宿主机模型目录（见 1.3 两种布局） |
| `served_model_name` | 是 | 模型标识，写入 dict.conf 的 `id` 字段，也是 gRPC 请求的 `model_name` |
| `port` | 否 | gRPC 服务端口，默认取 allinone_services 中 9n_predictor 条目的 port（9010） |
| `hardware_type` | 否 | 硬件类型：`gpu` / `npu` / `cpu`，默认 `gpu`。决定 9n_predictor 镜像（从 `gpu_image_name` / `npu_image_name` / `cpu_image_name` 选择；其余服务始终 `cpu_image_name`）及启动脚本环境变量（GPU 设 LD_LIBRARY_PATH+CUDA_VISIBLE_DEVICES，NPU source CANN toolkit+ASCEND_RT_VISIBLE_DEVICES，CPU 无设备变量）。向后兼容 `gpu_mode` 布尔值（`true`→`gpu`，`false`→`cpu`） |
| `device_ids` | 否 | 可见 GPU 设备列表，默认 `[0]`，映射为 `CUDA_VISIBLE_DEVICES` |
| `metrics` | 是 | `[acc]`、`[perf]`、`[replay]` 或组合（如 `[acc, perf]`、`[acc, perf, replay]`）；acc 先跑，失败即终止；replay 最后跑 |
| `serving_wait_time` | 否 | 后台启动后初始等待秒数，默认 10 |
| `serving_ready_timeout` | 否 | 就绪探测超时秒数，默认 601（对齐 ctr-regression-test max_launching_time） |
| `9n_predictor_extensiable_param` | 否 | 覆盖 gflags 参数，见 3.3 |
| `ctr_home` | 否 | 容器内 9n-predictor 发布包路径，默认空（自动解析为 `{outputs}/9n_predictor`） |
| `predictor_bins_path` | 否 | predictor 二进制相对 ctr_home 的子路径，默认空（bin/ 直接在 ctr_home 下）。配置在 allinone_services 的 9n_predictor 条目内，task YAML 顶层同名 key 向后兼容 |
| `enable_remoteps` | 否 | `true` 时部署 9n_remoteps 服务（可选，默认不部署） |
| `benchmark_target_service` | 否 | benchmark 请求目标服务：`9n_predictor`（默认，直连）或 `9n_proxy`（经代理转发） |
| `allinone_services` | 否 | 覆盖默认 allinone 服务列表（见 3.4） |
| `enabled_services` | 否 | 服务白名单，只部署列表中的服务（如 `[9n_predictor]`）；未声明时部署全部非可选服务（见 3.4） |
| `deployment` | 否 | 多机部署配置，`deployment.instances` 指定服务-主机映射（见 3.5） |
| `proxy_home` | 否 | 容器内 proxy 二进制根路径，默认空（自动解析为 `{outputs}/9n_proxy`） |
| `featureserver_home` | 否 | 容器内 featureserver 二进制根路径，默认空（自动解析为 `{outputs}/9n_featureserver`） |
| `9n_proxy_extensiable_param` | 否 | proxy gflags 覆盖（与 `9n_predictor_extensiable_param` 隔离，见 3.4） |
| `9n_featureserver_extensiable_param` | 否 | featureserver gflags 覆盖（与 `9n_predictor_extensiable_param` 隔离，见 3.4） |
| `remoteps_home` | 否 | 容器内 remoteps 二进制根路径，默认空（自动解析为 `{outputs}/9n_remoteps`） |
| `9n_remoteps_extensiable_param` | 否 | remoteps gflags 覆盖（与 `9n_predictor_extensiable_param` 隔离，见 3.4） |

### 3.2 benchmark 字段

`benchmark_type` 固定为 `ctr_bench`。

**精度（acc）**：

| 字段 | 默认 | 说明 |
| --- | --- | --- |
| `request_count` | 100 | 取多少条样本做分数对比 |
| `batch_size` | 1 | 每批请求包含的样本数 |

精度判定：对比 local_scores（pbtxt 基准）与 real_scores（gRPC 响应），按 diff 量级分桶
（1e-6 ~ 1e-1）。**所有 diff 必须 < 1e-5** 才判定 PASS。

**性能（perf）**：

| 字段 | 默认 | 说明 |
| --- | --- | --- |
| `request_count` | 1000 | 总请求数 |
| `batch_size` | 1 | 每批请求的样本数 |
| `concurrency` | 1 | 并发数（预留字段，当前串行发送） |

性能指标：总耗时内发送 `request_count` 个请求，计算 QPS 和平均延迟（ms）。

**流量回放（replay）**：

基于京东 Sharingan（写轮眼）流量回放平台，对已部署的 9n_predictor 执行真实流量回放，
通过 DiffRate / Pass 判定模型精度。与 acc 的区别：replay 无 Mock，9n_predictor 下游
（featureserver / jimdb 等）走真实环境；moduleinfo 和 traffic_signs 需在 Sharingan
平台预配，xtask 只引用。

| 字段 | 默认 | 说明 |
| --- | --- | --- |
| `sharingan_url` | `https://algo-devops.jd.com` | Sharingan 平台地址（ctr_config.json replay 块默认值） |
| `project` | 无（必填） | Sharingan moduleinfo 中的 project 名，需与平台预配一致 |
| `aalias` | 无（必填） | A 环境 JSF 别名（基线/生产），如 `pred-fundscale-unirank-ht-6`；`comparison.enabled` 时自动取 `comparison.base.jsf_alias`，无需配置 |
| `balias` | 无（必填） | B 环境 JSF 别名（待测），如 `pred-fundscale-unirank-ht-8layer-v6-2-test`；`comparison.enabled` 时自动取 `comparison.stage.jsf_alias`，无需配置 |
| `traffic_signs` | 无（必填） | 流量标志列表，需已在 Sharingan 平台录制就绪 |
| `size` | 100 | 每个 traffic_sign 的回放请求数 |
| `diff_threshold` | 0.01 | DiffRate 阈值，`diff_rate < threshold` 判定 PASS |
| `timeout` | 3600 | 回放轮询总超时秒数 |
| `poll_interval` | 30 | 轮询间隔秒数 |

replay 判定规则（每个 traffic_sign 独立判定，全部 PASS 才 overall_pass）：
- Sharingan 返回 `pass == true`，**或** `diff_rate < diff_threshold`
- 任一 traffic_sign 查询失败（errno != 0）或超时未完成 → 该 sign FAIL

**前提条件**：
1. 9n_predictor 及下游服务已通过 xtask 部署就绪
2. Sharingan 平台已完成 moduleinfo 预配（project、server-type=GRPC_SERVER、
   listen-addr 指向 9n_predictor）
3. traffic_signs 已在 Sharingan 平台录制
4. aalias（A 环境 JSF 别名）与 balias（B 环境 JSF 别名）已在 Sharingan
   moduleinfo 中配置，xtask 发起回放时必填

**replay 示例 YAML**：

```yaml
case_name: ctr_model_replay
engine_type: ctr
model_path: /mnt/cfs/ctr-regression-test/ctr-unit-test/models/twin-cross-120g-model-v3-ol/20261027124220181/tf_models
served_model_name: twin-cross-120g-model-v3-ol
hardware_type: gpu
device_ids: [0]
metrics: [replay]
serving_wait_time: 10
serving_ready_timeout: 601
benchmark:
  benchmark_type: ctr_bench
  replay:
    project: my-ctr-project          # Sharingan moduleinfo project
    aalias: pred-fundscale-unirank-ht-6              # A 环境 JSF 别名（基线/生产）
    balias: pred-fundscale-unirank-ht-8layer-v6-2-test  # B 环境 JSF 别名（待测）
    traffic_signs:                   # 已录制的流量标志
      - sign_daily_traffic
      - sign_promotion_traffic
    size: 200
    diff_threshold: 0.01
```

replay 可与 acc/perf 组合（如 `metrics: [acc, perf, replay]`），acc/perf 先跑，
replay 最后跑。

### 3.3 9n_predictor_extensiable_param

key-value 形式，覆盖 gflags 文件中的参数。已存在的参数用 sed 原地更新，不存在的追加到
文件末尾。支持按配置文件分组（`gflags` / `dict_conf` 子字典），扁平键默认归 gflags。

```yaml
9n_predictor_extensiable_param:
  # 模板已内置 -test 后缀别名（pred-fundscale-unirank-ht-8layer-v6-2-test），
  # 如需自定义别名再覆盖：
  # platform: my-custom-alias-test
  # jsf_protocol_server_alias: my-custom-alias-test
  # jsf_alias: my-custom-alias-test
  # 其他 gflags 参数按需覆盖
  batch_size: 200
  enable_cuda_graph: false
  # allinone 部署 remoteps 时启用 VVM
  enable_vvm: true
  # dict_conf 分组：渲染到 dict.conf JSON 扩展字段（不写入 gflags）
  # localps 模式下 ps_jsf_prefix 配在此处连生产 PS（仅消费不注册，
  # 不强制 test 标识，保留生产别名原值）；
  # predictor+remoteps 模式下 ps_jsf_prefix 配在 9n_remoteps_extensiable_param
  #（remoteps 定义自己的别名，predictor dict.conf 反向读取同值；
  #   remoteps 部署时强制 test 标识：不含 -test/_test 自动追加 -test，
  #   防止注册别名与生产 PS 冲突）
  # dict_conf:
  #   ps_jsf_prefix: pred-gp-g36281m115486-ht
```

**注意**：remoteps 部署时 `ps_jsf_prefix` 强制 test 标识——解析值不含 `-test`/`_test`
片段时自动追加 `-test`（如 `pred-gp-g36281m115486-ht` → `pred-gp-g36281m115486-ht-test`），
防止 remoteps 向 JSF 注册中心注册的别名与生产 PS 冲突（生产流量打到测试机器）。
localps 模式（连生产 PS，仅消费不注册）不强制，保留生产别名原值。

### 3.4 allinone 服务配置

CTR allinone 在同一宿主机上以独立容器运行多个服务（9n_predictor、9n_proxy、
9n_featureserver、9n_remoteps）。默认服务列表在 `config/ctr_config.json` 的
`allinone_services` 数组中定义，task YAML 可通过 `allinone_services` 字段整体覆盖。

**选择性部署（`enabled_services` 白名单）**：

默认部署全部非可选服务。只需部署部分服务时，通过 `enabled_services` 白名单指定，
无需重写整个 `allinone_services` 列表：

```yaml
# 只部署 9n_predictor，跳过 proxy / featureserver / remoteps
enabled_services: [9n_predictor]
```

- 白名单中的 optional 服务仍受 `enable_key` 控制（需同时开启对应开关）
- 与 `allinone_services` 整体覆盖正交：白名单对最终服务列表生效
- 未声明或为空列表时部署全部非可选服务（向后兼容）

每个服务条目的字段：

| 字段 | 必填 | 说明 |
| --- | --- | --- |
| `name` | 是 | 服务名，用于容器命名和日志标识 |
| `image_name` | 否 | 容器镜像名（不含 image_home 前缀）；默认留空，由代码解析（9n_predictor 按 `hardware_type` 从顶层 `gpu_image_name` / `cpu_image_name` / `npu_image_name` 选择，其余服务取 `cpu_image_name`）；非空时优先使用该值（显式覆盖） |
| `port` | 是 | 服务端口，各服务必须唯一 |
| `home` | 否 | 服务发布包根路径（容器内），默认空（自动解析为 `{outputs}/{服务默认目录}`）；与 `download_url` 配对：从哪下载 → 解压到哪 |
| `predictor_bins_path` | 否 | 仅 9n_predictor：二进制相对 home 的子路径，默认空（bin/ 直接在 home 下） |
| `startup_command` | 是* | 启动命令（`script_template` 的服务可留空） |
| `script_template` | 否 | 启动脚本模板名（位于 `xtask/serv_fmk/ctr_serv/`），如 `ctr_proxy_template.sh`；设置后从模板生成启动脚本（gflags heredoc + nohup），忽略 `startup_command` |
| `ready_endpoint` | 否 | 就绪探测端点，默认 `brpc_metrics`（代码内置 fallback） |
| `gpus` | 否 | docker run --gpus，默认空（不分配 GPU） |
| `shm_size` | 否 | docker run --shm-size，默认 `4g` |
| `download_url` | 否 | 发布包下载地址；非空时在依赖准备阶段下载 `.tgz` 并解压到服务 home 目录 |
| `optional` | 否 | `true` 时由 `enable_key` 控制是否部署，默认 false |
| `enable_key` | 否 | 可选服务的开关字段名，默认 `enable_{name}` |
| `shard_count` | 否 | 分片数，默认 1（不分片）；>1 时展开为多个容器（见下文） |

**启动方式优先级**：`script_template`（指定模板）> `startup_command`（静态命令）。
predictor 固定使用 `ctr_predictor_template.sh` 模板。

**扩展参数（gflags 覆盖）按服务隔离**：

模板生成的服务支持通过 task YAML 覆盖 gflags 参数，但各服务的扩展参数独立配置，
避免 predictor 的参数误注入 proxy 的 gflags 文件：

| 服务 | 扩展参数字段 | 说明 |
| --- | --- | --- |
| 9n_predictor | `9n_predictor_extensiable_param` | 覆盖 predictor gflags |
| 9n_proxy | `9n_proxy_extensiable_param` | 覆盖 proxy gflags（如 JSF 别名、超时） |
| 9n_featureserver | `9n_featureserver_extensiable_param` | 覆盖 featureserver gflags（如 platform 别名、限流） |
| 9n_remoteps | `9n_remoteps_extensiable_param` | 覆盖 remoteps gflags（如 business_domain、ps_timeout_ms）；`dict_conf` 分组的 `ps_jsf_prefix` 定义 remoteps JSF 别名前缀（`-platform` 只设前缀 `{ps_jsf_prefix}`，二进制按 ps_id/ps_count 自动追加 `-{i}-{n}`，最终注册 `{ps_jsf_prefix}-{i}-{n}`，predictor dict.conf 反向读取同值；强制 test 标识：不含 `-test`/`_test` 自动追加 `-test`，防生产别名冲突） |
| 其他模板服务 | `{base_name}_extensiable_param` | 按服务 base_name 命名 |

示例——为 proxy 覆盖 JSF 别名和超时：

```yaml
9n_proxy_extensiable_param:
  jsf_alias: proxy-my-test-alias
  jsf_protocol_server_alias: proxy-my-test-alias
  total_timeout_ms: 200
```

**9n_remoteps 分片部署**：

9n_remoteps 支持按分片数部署多个实例。设置 `shard_count: N` 后：

- 生成 N 个独立容器，命名 `{case_name}-9n_remoteps-{idx}-{timestamp}`
- 端口从 `port` 起递增：`port` ~ `port + N - 1`
- 模板中的分片 gflags 自动替换：`-ps_id={SHARD_INDEX}` → 分片序号，`-ps_count={SHARD_COUNT}` → 分片总数
- 展开后的服务名变为 `{name}-{idx}`（如 `9n_remoteps-0`、`9n_remoteps-1`）
- `startup_command` 中的 `{shard_index}` / `{shard_count}` 占位符替换为实际值（使用 startup_command 的场景）

示例——部署 4 分片 remoteps 并将 benchmark 发到 proxy：

```yaml
enable_remoteps: true
benchmark_target_service: 9n_proxy
allinone_services:
  # image_name 默认留空：9n_predictor 按 hardware_type 从顶层
  # gpu_image_name / cpu_image_name / npu_image_name 解析，
  # 其余服务始终取 cpu_image_name；
  # 需要独立镜像时为该服务显式设置 image_name 覆盖。
  - name: 9n_predictor
    port: 9010
    gpus: all
    shm_size: 8g
  - name: 9n_proxy
    port: 9110
    script_template: ctr_proxy_template.sh
  - name: 9n_featureserver
    port: 22690
    script_template: ctr_featureserver_template.sh
  - name: 9n_remoteps
    port: 8010
    script_template: ctr_remoteps_template.sh
    shard_count: 4          # 部署 4 个分片容器，端口 8010~8013，ps_id=0~3, ps_count=4
# proxy 专用 gflags 覆盖（与 predictor 的 9n_predictor_extensiable_param 隔离）
9n_proxy_extensiable_param:
  jsf_alias: proxy-fundscale-unirank-ht-test
  jsf_protocol_server_alias: proxy-fundscale-unirank-ht-test
```

**benchmark_target_service**：

benchmark 请求可发到不同服务：
- `9n_predictor`（默认）：直连 predictor 端口
- `9n_proxy`：经 proxy 转发，测试完整链路
- 分片服务（如 `9n_remoteps`）：目标被分片展开后回退到首个分片 `{target}-0`

### 3.5 多机部署（deployment.instances）

CTR allinone 默认将所有服务部署在同一宿主机上。通过 `deployment.instances` 可以将
服务分布到多台主机，模拟生产 PS+VM 多机架构：

```yaml
deployment:
  instances:
    - host: 10.0.0.1        # 主机 IP 或 SSH hostname
      role: predictor       # 该主机运行 9n_predictor
      device_ids: [0, 1]    # 该主机可见设备
    - host: 10.0.0.2
      role: proxy           # 该主机运行 9n_proxy
    - host: 10.0.0.3
      role: featureserver   # 该主机运行 9n_featureserver
```

**role 映射**：

| role | 服务 | 说明 |
| --- | --- | --- |
| `predictor` | 9n_predictor | 推理服务 |
| `proxy` | 9n_proxy | 代理服务 |
| `featureserver` | 9n_featureserver | 特征服务 |
| `remoteps` | 9n_remoteps | 远程 PS（可选） |

role 也可直接写完整服务名（如 `9n_predictor`），效果与 `predictor` 相同。

**多机行为**：

- **服务-主机映射**：`resolve_ctr_service_hosts` 从 `deployment.instances` 解析每个
  服务运行的主机；同一服务可多实例（多条 instance 同 role 不同 host），如分布式
  predictor 分片，此时映射值为逗号分隔主机列表
- **workspace 同步**：任务输出目录会自动同步（rsync）到所有远端主机，确保各主机
  容器内启动脚本/配置文件可用
- **远端容器**：每服务在各自主机上创建容器（通过 SSH HostExecutor 远程执行 docker）
- **就绪探测**：每个服务在自身主机地址上探测 `/brpc_metrics`（而非统一 host_addr）
- **健康检查**：在 benchmark 目标服务自己的容器中 `curl 127.0.0.1:{port}/brpc_metrics`
  （避免跨机网络问题）
- **benchmark 端点**：`benchmark_target_service` 指定的目标服务在远端时，请求自动
  发到该服务所在主机地址

**同主机多服务**：一条 instance 指定一个 role，同一主机可承载多个服务（多条 instance
同 host 不同 role）。

**多机 + remoteps 组合示例**（模拟生产 PS+VM 架构）：

```yaml
enable_remoteps: true
enable_vvm: true                    # 启用 PS+VM 架构
benchmark_target_service: 9n_proxy  # benchmark 经 proxy 转发
deployment:
  instances:
    - host: 10.0.0.1
      role: predictor
      device_ids: [0, 1]
    - host: 10.0.0.2
      role: proxy
    - host: 10.0.0.3
      role: featureserver
    - host: 10.0.0.4
      role: remoteps
# predictor+remoteps 协同：模板默认预发 jimdb（space 28531），无需覆盖凭据；
# business_domain 需与 jimdb 版本 key 前缀一致，predictor/remoteps 必须相同
9n_predictor_extensiable_param:
  enable_vvm: true
  business_domain: simple
9n_remoteps_extensiable_param:
  business_domain: simple
  dict_conf:
    ps_jsf_prefix: pred-gp-g36281m115486-ht  # remoteps 定义自己的别名：-platform 只设前缀，二进制按 ps_id/ps_count 自动追加 -{i}-{n}，最终注册 {ps_jsf_prefix}-{i}-{n}，predictor dict.conf 反向读取同值；强制 test 标识（不含 -test/_test 自动追加 -test，实际注册 pred-gp-g36281m115486-ht-test-{i}-{n}）
```

**注意**：CTR 多机不走 xLLM 的 ranktable/HCCL 路径（`engine_type: ctr` 时
`multi_host` 强制为 False），服务-主机映射完全由 `deployment.instances` 控制。

## 4. 默认配置（config/ctr_config.json）

任务 YAML 未声明的键回退到此配置：

| 键 | 默认值 | 说明 |
| --- | --- | --- |
| `image_home` | `9n-predictor` | 镜像名前缀 |
| `gpu_image_name` | `openeuler-cuda12.8-torch2.10-dev-20261008` | GPU 硬件镜像（仅 9n_predictor 使用） |
| `cpu_image_name` | `jd-train-cn-north-1-inner.jcr.service.jdcloud.com/optimus:9n-tritium-1.16.9-tf2.6.3-py38-cpu.119488976` | CPU 镜像（9n_proxy / 9n_featureserver / 9n_remoteps 始终使用；predictor 在 `hardware_type=cpu` 时使用） |
| `npu_image_name` | `openeuler24.03-cann9.0.0-dev` | NPU 硬件镜像（仅 9n_predictor 使用） |
| `https_proxy_url` / `http_proxy_url` | `http://bamboo-proxy.jd.com:80` | 下载发布包时代理 |
| `serving_wait_time` | 10 | 后台启动后初始等待秒数 |
| `benchmark_timeout` | 3600 | 基准测试超时秒数 |
| `security_opt` | `["seccomp=unconfined"]` | docker run --security-opt，对所有容器生效 |
| `benchmark_target_service` | `9n_predictor` | benchmark 请求目标服务 |
| `allinone_services` | （4 个服务定义） | allinone 服务列表（见 3.4），各条目含 name/port/home/predictor_bins_path（仅 predictor）/download_url/gpus/shm_size/optional 等 |
| `replay.sharingan_url` | `https://algo-devops.jd.com` | Sharingan 平台地址 |
| `replay.aalias` | 空 | A 环境 JSF 别名（基线/生产），task YAML 必填覆盖；`comparison.enabled` 时自动取 `comparison.base.jsf_alias` |
| `replay.balias` | 空 | B 环境 JSF 别名（待测），task YAML 必填覆盖；`comparison.enabled` 时自动取 `comparison.stage.jsf_alias` |
| `replay.size` | 100 | 每个 traffic_sign 的回放请求数，task YAML 可覆盖 |
| `replay.diff_threshold` | 0.01 | DiffRate 阈值 |
| `replay.timeout` | 3600 | 回放轮询总超时秒数 |
| `replay.poll_interval` | 30 | 轮询间隔秒数 |

注：`ctr_home`/`proxy_home`/`featureserver_home`/`remoteps_home`/`predictor_bins_path`
已移入 allinone_services 条目（`home`/`predictor_bins_path` 字段），task YAML 顶层
同名 key 保留向后兼容。`hardware_type` 为每任务属性，应在 task YAML 中指定
（未指定时回退 `gpu`）。`serving_ready_timeout`/`ready_check_interval` 在 task YAML
中指定（代码内置 fallback 601/10）。

## 5. 输出说明

任务输出目录（如 `/workspace/outputs/twin_cross_ctr_acc_perf/`）包含：

| 文件/目录 | 说明 |
| --- | --- |
| `start_ctr_9n_predictor.sh` | predictor 服务启动脚本（模板生成） |
| `start_ctr_9n_proxy.sh` | proxy 服务启动脚本（模板生成） |
| `start_ctr_9n_featureserver.sh` | featureserver 服务启动脚本（模板生成） |
| `start_ctr_9n_remoteps-{idx}.sh` | remoteps 分片启动脚本（模板生成，启用时） |
| `conf/9n_predictor_server.gflags` | predictor gflags 配置（含 extensiable_param 覆盖） |
| `conf/9n_proxy.gflags` | proxy gflags 配置（含 9n_proxy_extensiable_param 覆盖） |
| `conf/9n_feature_server.gflags` | featureserver gflags 配置（含 9n_featureserver_extensiable_param 覆盖） |
| `conf/9n_remoteps.gflags` | remoteps gflags 配置（含 9n_remoteps_extensiable_param 覆盖，启用时） |
| `conf/dict.conf` | 模型注册配置 |
| `logs/9n_predictor_server.log` | predictor 服务运行日志 |
| `logs/9n_predictor_server.pid` | predictor 服务进程 PID |
| `logs/9n_proxy.log` | proxy 服务运行日志 |
| `logs/9n_proxy.pid` | proxy 服务进程 PID |
| `logs/9n_feature_server.log` | featureserver 服务运行日志 |
| `logs/9n_feature_server.pid` | featureserver 服务进程 PID |
| `run_ctr_test.sh` | 生成的基准测试包装脚本 |
| `ctr_bench_test.py` | 生成的基准测试 Python 脚本（acc/perf） |
| `ctr_replay_test.py` | 生成的流量回放 Python 脚本（replay，纯 stdlib） |
| `protos/` | 内联 proto 文件副本 |
| `ctr_acc_result.json` | 精度结果：`{accept_diff, name2diff}` |
| `ctr_perf_result.json` | 性能结果：`{total_requests, elapsed_seconds, qps, avg_latency_ms}` |
| `ctr_replay_result.json` | 流量回放结果：`{overall_pass, job, session_count, sign_results, ...}` |
| `rt_{tensor_name}` | 精度测试的实际响应分数文件（每行一个 float） |
| `real_output_tensor_name.json` | 响应中的 output tensor 名称列表 |

**精度结果示例**：

```json
{
  "accept_diff": true,
  "name2diff": {
    "output_0": {
      "less_1e_6": 100.0,
      "less_1e_5": 0.0,
      "less_1e_4": 0.0,
      "less_1e_3": 0.0,
      "less_1e_2": 0.0,
      "less_1e_1": 0.0,
      "less_1e_0": 0.0
    }
  }
}
```

`accept_diff: true` 表示所有分数 diff < 1e-5，精度 PASS。

**性能结果示例**：

```json
{
  "total_requests": 1000,
  "elapsed_seconds": 12.34,
  "qps": 81.04,
  "avg_latency_ms": 12.34
}
```

**流量回放结果示例**：

```json
{
  "benchmark_type": "ctr_bench",
  "sharingan_url": "https://algo-devops.jd.com",
  "project": "my-ctr-project",
  "traffic_signs": ["sign_daily_traffic"],
  "aalias": "pred-fundscale-unirank-ht-6",
  "balias": "pred-fundscale-unirank-ht-8layer-v6-2-test",
  "size": 200,
  "diff_threshold": 0.01,
  "job": "xtask_1732338000",
  "session_count": 1,
  "overall_pass": true,
  "sign_results": {
    "sign_daily_traffic": {
      "errno": 0,
      "errmsg": "",
      "progress": 100.0,
      "diff_rate": 0.002,
      "pass": false,
      "threshold_pass": true,
      "sign_pass": true,
      "badcases": []
    }
  }
}
```

`overall_pass: true` 表示所有 traffic_sign 均判定 PASS（pass=true 或
diff_rate < diff_threshold）。

## 6. 常见问题

### 服务启动失败

查看 `logs/9n_predictor_server.log` 尾部。常见原因：
- 端口被占用（修改 `port`）
- dict.conf 模型路径不对（检查 `model_path` 是否包含 tf_models 目录）
- GPU 显存不足（检查 `device_ids`）

### 安装包下载失败

下载命令（`wget` + `tar`）的输出随容器执行回显到任务日志，搜索
`Downloaded and extracted` 或 `wget` 关键字定位。常见原因：
- `download_url` 不可达（检查 URL 有效性与网络连通性）
- 磁盘空间不足（解压 .tgz 需要额外空间）

### 精度测试 FAIL

查看 `ctr_acc_result.json` 中 `name2diff` 各分桶百分比。如果 `less_1e_5` 及以上分桶
非零，说明响应分数与基准差异过大。常见原因：
- 模型版本与测试数据不匹配
- `served_model_name` 与实际注册的模型 id 不一致

### benchmark 假成功

`run_ctr_test.sh` 开头有 `set -e`，Python 脚本异常退出时 shell 退出码非 0。如果仍出现
假成功，检查输出目录是否有 `ctr_acc_result.json` / `ctr_perf_result.json`。

### 流量回放（replay）FAIL

查看 `ctr_replay_result.json` 中 `sign_results` 各 traffic_sign 的详细字段。常见原因：
- `errno != 0`：Sharingan API 报错，查看 `errmsg`（如 project 不存在、traffic_sign 未录制）
- `progress < 0`：轮询超时未完成，适当增大 `benchmark.replay.timeout`
- `diff_rate >= diff_threshold` 且 `pass == false`：模型精度与录制流量基线差异过大，
  检查模型版本是否与录制时一致，或适当放宽 `diff_threshold`
- Sharingan 平台 moduleinfo 未预配：需在平台上为 project 配置 server-type=GRPC_SERVER、
  listen-addr 指向 9n_predictor 服务地址
- 容器内无法访问 Sharingan：检查容器网络是否能连通 `sharingan_url`

注意：replay 脚本即使 FAIL 也正常退出（写结果文件后 exit 0），确保 scheduler
后处理能读取 `ctr_replay_result.json` 并记录 `benchmark_replay_result`。

### 只跑性能不跑精度

```yaml
metrics: [perf]
benchmark:
  benchmark_type: ctr_bench
  perf:
    request_count: 1000
    batch_size: 1
```

### 只跑流量回放

```yaml
metrics: [replay]
benchmark:
  benchmark_type: ctr_bench
  replay:
    project: my-ctr-project
    aalias: pred-fundscale-unirank-ht-6               # A 环境（基线/生产）
    balias: pred-fundscale-unirank-ht-8layer-v6-2-test  # B 环境（待测）
    traffic_signs: [sign_daily_traffic]
```

### allinone 某个服务未就绪

`wait_ctr_serv_start` 依次轮询各服务端口，日志会显示哪个服务超时：
```
CTR service 9n_proxy failed to start within 601 seconds (port 9011).
```
排查方向：
- 该服务镜像不存在（9n_predictor 检查 `hardware_type` 对应的顶层镜像名，其余服务检查 `cpu_image_name`；或 `allinone_services` 中显式覆盖的 `image_name`）
- 端口被占用（分片服务端口范围与其他服务冲突时启动前会报 ValueError）
- `startup_command` 配置错误（PLACEHOLDER 未替换为真实启动命令）

### 分片端口冲突

分片展开后端口从 `port` 递增到 `port + shard_count - 1`，若该范围与其他服务端口
重叠，`get_allinone_services` 会抛出 `Duplicate service ports` 错误。解决方式：
调整 `port` 或 `shard_count` 使端口范围不重叠。

### 多机部署失败

多机部署（`deployment.instances`）常见问题：
- **SSH 连接失败**：检查 `config/ssh_hosts.json` 中是否已配置远端主机凭据，
  远端主机需可免密登录且安装 docker
- **workspace 同步失败**：任务输出目录通过 rsync 同步到远端，检查网络连通性
  和远端磁盘空间
- **远端容器创建失败**：远端主机需预拉取 CTR 镜像（9n_predictor 所在主机按
  `hardware_type` 对应的顶层镜像名，其余服务主机只需 `cpu_image_name`），
  或确保可访问镜像仓库
- **服务间网络不通**：各服务在自己的主机上探测 `/brpc_metrics`，但跨机服务调用
  （如 predictor → remoteps）需确保主机间网络可达；健康检查在目标服务自身容器内
  执行 `curl 127.0.0.1`，不受跨机网络影响