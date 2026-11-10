# CTR (9n_predictor) 引擎实现文档

本文面向 xTask 开发者，描述 CTR 引擎（9n_predictor）基准测试能力的完整实现：
模块结构、数据流、服务部署流程、基准测试流程、proto 依赖和关键设计决策。

用户使用文档见 [ctr_user_guide.md](ctr_user_guide.md)。

## 1. 概述

CTR 引擎对齐 9n-predictor `docker/openeuler24.03-cuda12.8-torch2.10` 镜像构建逻辑和
run.sh 启动流程，在 xTask 中实现端到端的"编译 → 启动 → 基准测试 → 结果处理"能力。

与 xLLM 等引擎的关键差异：

| 维度 | xLLM | CTR (9n_predictor) |
| --- | --- | --- |
| 服务端 | Python 进程 | C++ 二进制（bazel 编译） |
| 配置方式 | CLI 参数 | gflags 文件 + dict.conf (JSON) |
| 模型注册 | `--served-model-name` | dict.conf JSON 数组 |
| 依赖准备 | download_xllm.sh | 容器内 bazel 编译 |
| 就绪检测 | HTTP /health | HTTP /brpc_metrics 返回 200 |
| 基准测试 | AISBench / EvalScope | ctr_bench（gRPC + TFRecord 分数 diff） |
| 多机 | 支持 | 仅单机 |

**自包含设计**：CTR 基准测试不挂载、不 clone ctr-regression-test 仓库。9n_model_proto
通过容器内 git clone 获取；aipaas PredictResult / TF SequenceExample proto 内联到
`xtask/benchmarks/ctr_bench/protos/`；全部业务逻辑（SequenceExampleClient /
PredictorClient / parse_pbtxt / score_diff）内联到模板文件。

## 2. 模块结构

```text
xtask/
├── core/scheduler.py                        # CTR 分发：容器配置、编译、启动、就绪、benchmark
├── serv_fmk/ctr_serv/
│   ├── generate_ctr_serv.py                 # 编译命令生成、启动脚本生成、就绪检测
│   └── ctr_serv_template.sh                 # 启动脚本模板（gflags heredoc + dict.conf + nohup）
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
tests/e2e/ctr/ctr_model_acc_perf.yaml        # 端到端 YAML 示例
```

## 3. 数据流总览

```text
┌─────────────────────────────────────────────────────────────────┐
│ scheduler.run_scheduler                                          │
│                                                                  │
│  1. 创建容器（SSH 凭据挂载 / TERM / GIT_SSH_COMMAND / bazel 缓存）│
│  2. 后台 bazel 编译（docker exec -d + 退出码文件轮询）            │
│  3. 执行 start_ctr_serv.sh（gflags/dict.conf 生成 + nohup 启动）  │
│  4. 轮询 /brpc_metrics 就绪                                      │
│  5. 执行 run_ctr_test.sh                                         │
│     ├─ SSH 凭据设置                                              │
│     ├─ pip 依赖兜底（grpcio/protobuf/grpcio-tools）              │
│     ├─ git clone 9n_model_proto                                  │
│     ├─ grpc_tools.protoc 编译 → /tmp/ctr_protos                  │
│     └─ python3 ctr_bench_test.py                                 │
│        ├─ acc: TFRecord → SequenceExample → gRPC → score diff    │
│        └─ perf: 计时请求 → QPS / 延迟                             │
│  6. 结果后处理（ctr_bench_postprocess.py）                       │
└─────────────────────────────────────────────────────────────────┘
```

## 4. 服务部署模块

### 4.1 generate_ctr_serv.py

核心函数：

| 函数 | 职责 |
| --- | --- |
| `generate_ctr_compile_command` | 生成容器内编译命令：SSH 凭据复制 → gitconfig → GIT_SSH_COMMAND → safe.directory → `./compile.sh -v {version} -g {gpu_flag} -n 0 -m {mode}`（`gpu_flag`：gpu=1，npu/cpu=0）；产物已存在且未开 force_compile 时跳过 |
| `generate_ctr_compile_background_command` | 后台编译版本：输出重定向到 `/tmp/ctr_compile.log`，退出码写入 `/tmp/ctr_compile.exit_code` |
| `wait_ctr_compile` | 轮询退出码文件，每 30 秒打印日志尾部；超时后 pkill 终止编译进程 |
| `generate_ctr_script` | 从 `ctr_serv_template.sh` 生成启动脚本：占位符替换 + serving_extensiable_param sed 注入 |
| `generate_ctr_serv_commands` | 组装 `cd {output_dir}; bash start_ctr_serv.sh;` 命令 |
| `check_ctr_serv_ready` | HTTP GET `/brpc_metrics`，返回 200 视为就绪 |
| `wait_ctr_serv_start` | 轮询就绪检测，超时由 `serving_ready_timeout`（默认 601 秒）控制 |
| `update_gflag_file` / `update_dict_conf` | gflags 参数更新 / dict.conf 写入 + md5 校验文件（供单元测试和扩展使用） |

### 4.2 ctr_serv_template.sh

启动脚本模板，执行流程：

1. **二进制检查**：验证 `{CTR_HOME}/output/bin/9n_predictor_server` 存在
2. **清理旧运行时目录**：`./logs`、`./jsf`、`./ducc_data`、core 文件
3. **生成 conf 配置**（heredoc 写入当前目录 `conf/`）：
   - `9n_predictor_server.gflags`：对齐生产 pred-gp-golden-process-rank 配置（JSF/DUCC/限流/CUDA Graph 等），单机场景 `--enable_vvm=false`
   - `processor_set.conf` / `processor.conf`：GeneralInference + TFModelProcessor
   - `jsf-consumer.xml`：JSF 日志和注册中心配置
4. **扩展参数注入**：`serving_extensiable_param` 通过 sed 原地更新或追加到 gflags 文件
5. **模型注册 dict.conf**：自动探测模型数据目录（4 级回退逻辑），写入 `{"id", "path", "update_interval": -1}` JSON 数组 + md5 校验文件
6. **环境设置**：按 `hardware_type` 分支——GPU 导出 `LD_LIBRARY_PATH`（CUDA 12.8 + TensorRT 11.2.1.2）和 `CUDA_VISIBLE_DEVICES`；NPU source Ascend toolkit 并设置 `ASCEND_RT_VISIBLE_DEVICES`；CPU 无设备环境变量
7. **后台启动**：`nohup` 启动二进制，PID 写入 `./logs/9n_predictor_server.pid`，sleep 2 后检查进程是否立即退出

模板占位符：`{PORT}`、`{MODEL_PATH}`、`{MODEL_ID}`、`{CTR_HOME}`、`{HARDWARE_TYPE}`、
`{GPU_MODEL_GFLAG}`、`{ENABLE_GE_INFER_ENGINE}`、`{VISIBLE_DEVICES}`、`{PREDICTOR_BINS_PATH}`、`$CTR_EXTENSIABLE_GFLAGS`。

### 4.3 scheduler.py CTR 分发

| 位置 | 职责 |
| --- | --- |
| 容器配置生成 | `--gpus all`、`--shm-size=8g`、`--security-opt seccomp=unconfined`、`--network host`、`--privileged`；SSH 凭据挂载 `~/.ssh → /mnt/host-ssh:ro`、`~/.gitconfig → /mnt/host-gitconfig:ro`；环境变量 `TERM=xterm`、`GIT_SSH_COMMAND`、`PREDICTOR_BAZEL_OUTPUT_BASE` |
| 编译阶段 | `generate_ctr_compile_background_command` → `exec_in_container(detach=True)` → `wait_ctr_compile` 轮询 |
| 启动阶段 | `generate_ctr_serv_commands` → `exec_in_container` 同步执行启动脚本（脚本内部 nohup 后台启动，立即返回） |
| 就绪等待 | `wait_serv_start` → `wait_ctr_serv_start` 轮询 `/brpc_metrics` |
| benchmark 分发 | `benchmark_type == "ctr_bench"` → `generate_ctr_bench_script` |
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
子配置，`host_addr` 为 `0.0.0.0` 时自动改为 `127.0.0.1`。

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

### 7.3 后台编译 + 退出码文件轮询

**问题**：bazel 编译 30+ 分钟，`docker exec` 同步执行会因 PIPE 缓冲长时间无输出，看起来 hang 住。

**方案**：编译通过 `docker exec -d` 后台执行，输出重定向到 `/tmp/ctr_compile.log`，退出码
写入 `/tmp/ctr_compile.exit_code`。`wait_ctr_compile` 每 30 秒检查退出码文件并打印日志尾部，
超时后 `pkill -TERM -f compile.sh / bazel` 终止。

### 7.4 nohup 后台启动 + brpc_metrics 就绪检测

**问题**：scheduler 的 `exec_in_container` 同步执行启动脚本，若二进制前台运行将永久阻塞。

**方案**：启动脚本用 `nohup` 后台运行二进制（PID 写入 `./logs/9n_predictor_server.pid`），
脚本立即退出；scheduler 通过轮询 HTTP `/brpc_metrics` 返回 200 检测就绪。启动脚本 sleep 2
后检查进程是否立即退出（配置错误/端口占用），失败时打印日志尾部。

### 7.5 单机场景 enable_vvm=false

**问题**：生产环境为多机 PS+VM 架构（`--enable_vvm=true`），单机测试场景开启会导致启动失败。

**方案**：gflags heredoc 中固定 `--enable_vvm=false`；dict.conf 模型注册项加
`"update_interval": -1` 禁用热更新。测试场景通过 `serving_extensiable_param` 覆盖 JSF 别名
（加 `-test` 后缀），避免注册到生产别名。

### 7.6 SSH 凭据中转目录方案

**问题**：bazel git fetch 和 git clone 9n_model_proto 都需要 SSH 凭据。直接挂载
`~/.ssh → /root/.ssh` 会因宿主文件属主非 root 导致 OpenSSH 报 "Bad owner or permissions"。

**方案**：挂载到中转目录 `/mnt/host-ssh:ro`，脚本内 `cp -a` 复制到 `/root/.ssh` 后
`chown -R root:root` + `chmod 700/600` 修正权限。`GIT_SSH_COMMAND` 设置
`StrictHostKeyChecking=no` 绕过主机密钥验证。

## 8. 测试覆盖

| 测试文件 | 覆盖范围 |
| --- | --- |
| `tests/test_ctr_bench.py`（36 个测试） | 脚本生成、占位符替换、proto 复制、shell 流程（clone/protoc/SSH/pip/proto_root）、模板业务逻辑完整性、import 路径 |
| `tests/test_ctr_serv.py` | 编译命令生成、gflags 更新、dict.conf 写入、就绪检测、启动脚本生成、扩展参数注入 |
| `tests/test_task_scheduler.py` | CTR 容器配置、benchmark 分发、编译阶段集成 |
| `tests/test_container_manager.py` | 容器创建、exec_in_container、路径映射 |

运行方式：

```bash
python3.11 -m unittest tests.test_ctr_bench tests.test_ctr_serv -v
```