# xTask 实现文档

本文面向 xTask 开发者，描述框架的整体架构、核心流程、模块职责和扩展规范。

各引擎专项文档：
- CTR 引擎：[ctr_engine_implementation.md](ctr_engine_implementation.md)
- CTR 使用指南：[ctr_user_guide.md](ctr_user_guide.md)
- xLLM YAML 编写：[xllm_yaml_authoring_guide.md](xllm_yaml_authoring_guide.md)

## 1. 概述

xTask 是基于国产芯片（昇腾 NPU）推理框架的任务流自动化测试框架，覆盖
"任务定义 → 容器准备 → 服务启动 → 基准测试 → 结果处理 → 清理" 全生命周期。

支持的推理引擎与基准测试工具：

| 引擎 | 基准测试工具 | 说明 |
| --- | --- | --- |
| xllm | AISBench / EvalScope | 主力引擎，支持单机/多机、PD 部署 |
| vllm-ascend | vllm_bench / vllm_tech_bench | vLLM 昇腾适配 |
| mindie | — | MindIE（TODO） |
| ctr | ctr_bench | 9n_predictor，CUDA GPU，gRPC 分数 diff |

## 2. 总体架构

```text
┌─────────────────────────────────────────────────────────────┐
│ main.py  (CLI 入口)                                          │
│   arg_parser → task_parser → execution_workflow              │
│   parameter_search(TPE) / auto_assessment                    │
└────────────────────────┬────────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────┐
│ core/task_scheduler.py  (TaskScheduler 七阶段生命周期)        │
│  load → prepare_container → prepare_deps → start_service     │
│  → run_benchmark → finalize → cleanup                        │
└────────────────────────┬────────────────────────────────────┘
                         │
┌───────────────┬────────▼─────────┬──────────────────────────┐
│ serv_fmk/     │ benchmarks/      │ core/                     │
│ (引擎接入)     │ (基准测试)       │ (调度核心)                 │
│ xllm_serv     │ aisbench         │ scheduler.py (4000+ 行)   │
│ vllm_ascend   │ evalscope        │ service_group (多机)       │
│ mindie_serv   │ vbench           │ result_processor          │
│ ctr_serv      │ ctr_bench        │ ranktable_manager         │
│ serv_common   │ base_benchmark   │ external_service          │
└───────────────┴──────────────────┴──────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────┐
│ utils/  (基础设施)                                           │
│  container_manager (Docker/nerdctl)                          │
│  host_executor (SSH 远程执行)                                 │
│  hccl_ranktable (HCCL 组网)                                   │
│  watchdog (NPU 进程监控)                                      │
│  resource_sync / workspace_sync                               │
└─────────────────────────────────────────────────────────────┘
```

## 3. 目录结构

```text
xTask/
├── main.py                          # CLI 入口
├── config/                          # 引擎配置 (xllm/ctr/vllm/mindie/sglang)
├── docs/                            # 文档
├── tests/                           # 单元测试 + e2e YAML + case_group
├── tools/                           # 独立工具脚本 (cron 构建、数据采集等)
├── third_party/bench-reporter/      # 可选结果上报插件
└── xtask/
    ├── benchmarks/                  # 基准测试接入层
    │   ├── base_benchmark.py        #   后处理分发入口
    │   ├── aisbench/                #   AISBench (含 SWE-bench)
    │   ├── evalscope/               #   EvalScope
    │   ├── vbench/                  #   VBench (视频 i2v)
    │   ├── ctr_bench/               #   CTR gRPC 基准测试
    │   └── vllm_tech_bench/         #   vLLM 技术基准
    ├── core/                        # 调度核心
    │   ├── scheduler.py             #   核心调度器 (七阶段实现)
    │   ├── task_scheduler.py        #   TaskScheduler 框架
    │   ├── service_group.py         #   多机组网 / PD 部署
    │   ├── ranktable_manager.py     #   HCCL ranktable 管理
    │   ├── result_processor.py      #   结果校验 / 基线比对
    │   ├── result_workbook.py       #   结果工作簿 (Excel)
    │   ├── external_service.py      #   外部服务模式
    │   └── pd_control_service.py    #   PD 控制面
    ├── serv_fmk/                    # 引擎接入层
    │   ├── serv_common.py           #   统一就绪检测入口
    │   ├── xllm_serv/               #   xLLM 启动脚本生成
    │   ├── vllm_ascend_serv/        #   vLLM Ascend
    │   ├── mindie_serv/             #   MindIE (TODO)
    │   └── ctr_serv/                #   CTR 编译/启动/就绪
    ├── tasks/                       # 任务层
    │   ├── task_parser.py           #   YAML 解析 / case_group / 笛卡尔积
    │   ├── base_task.py             #   TaskConfig / BenchmarkConfig
    │   ├── execution_workflow.py    #   任务队列编排
    │   ├── parameter_search.py      #   TPE 参数搜索
    │   ├── auto_assessment.py       #   自动评估
    │   ├── assessment_report.py     #   评估报告
    │   └── topology_search.py       #   拓扑搜索
    ├── utils/                       # 基础设施
    │   ├── container_manager.py     #   Docker/nerdctl 容器管理
    │   ├── host_executor.py         #   SSH 远程命令执行
    │   ├── hccl_ranktable.py        #   HCCL ranktable 生成
    │   ├── watchdog.py              #   NPU 进程监控 / HBM 等待
    │   ├── arg_parser.py            #   CLI 参数解析与校验
    │   ├── resource_sync.py         #   远程资源同步
    │   ├── workspace_sync.py        #   工作空间同步
    │   └── openme.py                #   京ME 消息通知（见 openme_user_guide.md）
    └── datasets/                    # 数据集管理
        ├── dataset_manger.py        #   数据集下载/校验
        └── gsm8k/ custom/           #   内置数据集
```

## 4. 核心流程

### 4.1 入口流程 (main.py)

```text
main()
  ├── init_logger()
  ├── parse_and_validate_arguments()        # arg_parser.ArgumentChecker
  │     校验 --case_name / --case_group / --template / --model_name 四种输入源
  ├── run_validated_workflow()
  │     ├── OpenMeClient                    # 京ME 通知（可选，--jdme_notify 开启，见 openme_user_guide.md）
  │     ├── para_set + tpe → run_tpe_parameter_search()   # Optuna TPE 搜索
  │     └── run_task_workflow()
  │           └── TaskExecutionWorkflow.run()
  │                 ├── _initialize_queue()  # task_parser.get_tasks() 展开任务队列
  │                 ├── 循环执行每个 task_key
  │                 │     ├── run_task() → run_scheduler() 或 session_trial
  │                 │     ├── auto_assessor() → 自动评估追加任务到队列
  │                 │     └── reporter.record_result()
  │                 └── _close()             # 关闭 session + 生成评估报告
  └── report_benchmark_if_available()       # bench-reporter 插件（XTASK_BENCH_REPORT=1）
```

三种运行模式：

| 模式 | 触发参数 | 行为 |
| --- | --- | --- |
| 普通执行 | 默认 | 每个任务独立走完整七阶段生命周期 |
| 参数搜索 | `--assess_test_type=para_set` | 笛卡尔积或 TPE 搜索，每组合一次 benchmark |
| 自动评估 | `--assess_test_type=auto_assess` | 服务保持运行，多次 benchmark trial 复用 session |

### 4.2 任务解析 (task_parser.py)

任务配置来源优先级：`--template` > `--case_name` > `--case_group` > `--model_name` 直接参数。

- **case_group 展开**：`tests/case_group/<group>` 文件每行一个 case_name，逐个加载 YAML。
- **参数笛卡尔积**：YAML 中 `benchmark.perf` / `benchmark.acc` 的列表参数（如
  `batch_size: [1, 4, 8]`）展开为多个任务，case_name 自动追加 `_bs-{值}` 后缀。
- **输出路径**：`outputs/<case_name>/`，每个任务独立目录。

TaskConfig（`base_task.py`）是任务的运行时配置，由 YAML 加载后以 dict 传递。

### 4.3 调度器七阶段 (TaskScheduler)

`core/task_scheduler.py` 定义框架，`core/scheduler.py` 提供实现：

| 阶段 | 实现函数 | 职责 |
| --- | --- | --- |
| load_task_and_engine | `_load_task_and_engine` | 加载 YAML → TaskConfig，读取引擎配置，生成启动/基准命令 |
| prepare_container | `_prepare_container` | 创建容器（Docker/nerdctl），挂载模型/数据/SSH/工作空间 |
| prepare_runtime_dependencies | `_prepare_runtime_dependencies` | 容器内安装依赖（xLLM 下载/CTR bazel 编译/工具下载） |
| start_and_wait_service | `_start_and_wait_service` | 启动推理服务，轮询就绪（HTTP 健康检查），多机编排 service_group |
| run_benchmark_and_process | `_run_benchmark_and_process` | 执行基准命令，NPU watchdog 守护，结果后处理 + 基线比对 |
| finalize_result | `_finalize_result` | 写入结果 JSON / Excel 工作簿 |
| cleanup | `_cleanup_scheduler` | 停服务、清理 SHM/HBM、删容器、归档日志 |

短路机制：任一前置阶段失败（`context.complete = True`）后，后续阶段跳过，
直接进入 cleanup → finalize。

### 4.4 命令生成 (generate_commands)

`_load_task_and_engine` 阶段调用 `generate_commands()` 生成两个命令字符串：

- **startup_cmd**：按引擎分发到 `serv_fmk/<engine>/generate_*_serv.py`
- **benchmark_cmd**：按 benchmark_type 分发到 `benchmarks/<type>/generate_*_script.py`

特殊路径：
- **external_service** 模式：只生成 benchmark_cmd，不启动服务（对接已部署的外部服务）
- **多机部署**（`deployment.instances`）：`service_group.build_service_plans()` 规划
  每个实例的 host/role/device/port，逐实例生成启动脚本

## 5. 模块详解

### 5.1 引擎接入层 (serv_fmk/)

每个引擎一个子目录，提供三个核心能力：

| 能力 | 函数命名规范 | 说明 |
| --- | --- | --- |
| 启动命令生成 | `generate_<engine>_serv_commands()` | 返回 shell 命令字符串，在容器内执行 |
| 就绪检测 | `wait_<engine>_serv_start()` | 轮询 HTTP 端点，返回 bool |
| 编译/依赖准备 | `generate_<engine>_compile_*()` | CTR 特有：bazel 后台编译 + 轮询 |

统一入口：`serv_common.wait_serv_start(engine, ...)` 按引擎名分发就绪检测。

启动脚本通过模板替换生成（如 `xllm_single_card_template.sh`、`ctr_predictor_template.sh`），
写入 `outputs/<case_name>/` 后在容器内 `bash` 执行。

### 5.2 基准测试层 (benchmarks/)

每个 benchmark 工具一个子目录，提供两个核心能力：

| 能力 | 函数命名规范 | 说明 |
| --- | --- | --- |
| 脚本生成 | `generate_<bench>_script()` | 生成容器内执行的 shell 命令 |
| 结果后处理 | `<bench>_post_process()` / `<bench>_acc_post_process()` | 解析输出 JSON，提取指标 |

后处理分发入口：`base_benchmark.result_postprocess()` / `acc_result_postprocess()`
按 `benchmark_type` 分发。

结果后处理返回 `(post_processed_result, benchmark_outputdir)`：
- perf：提取 QPS / TTFT / TPOT / E2EL 等指标（`ResultSummary` 数据类）
- acc：提取精度值，与基线比对（`check_accuracy_within_threshold`）

### 5.3 容器管理 (utils/container_manager.py)

- `ContainerConfig`：容器配置数据类（镜像、端口、挂载、环境变量、GPU/NPU 设备）
- `ContainerManager`：Docker/nerdctl 命令封装
  - `create_container()` / `start_container()` / `cleanup()`
  - `exec_in_container()`：`docker exec` 执行命令，支持 timeout / detach 模式
  - `path_mapping_in_container()`：宿主机路径 ↔ 容器路径映射
- 路径映射约定：宿主机 `outputs/<case>/` ↔ 容器 `/workspace/outputs/<case>/`

### 5.4 远程执行 (utils/host_executor.py)

多机部署时通过 SSH 在远程主机执行命令：
- `create_host_executor()`：创建 SSH 执行器（支持密码/密钥认证）
- `upload()` / `download()`：文件传输
- 本地主机自动走 subprocess，无需 SSH

### 5.5 HCCL 组网 (utils/hccl_ranktable.py + core/ranktable_manager.py)

多机 NPU 训练/推理需要 HCCL ranktable：
- `generate_hccl_ranktable.py`：从主机列表生成 ranktable JSON
- `ranktable_manager.py`：调度器集成，多机启动前自动生成并分发 ranktable

### 5.6 NPU 监控 (utils/watchdog.py)

benchmark 执行期间守护 NPU 进程状态：
- `NpuProcessGuard`：轮询 `npu-smi` 检测进程异常（崩溃/僵尸）
- HBM 等待：服务停止后等待 HBM 显存释放，避免下一用例 HCCL 初始化失败
- CTR 引擎使用 CUDA GPU，跳过 NPU watchdog

### 5.7 结果处理 (core/result_processor.py)

- `verify_result()`：校验 benchmark 结果是否达标
  - perf：与基线比对（`output_tps_avg` 等指标，支持 band/lt/gt 比较）
  - acc：精度阈值检查
- `write_result()`：写入 `outputs/<case_name>/<case_name>.json` + Excel 工作簿
- 失败分类：`FAILURE_XLLM` / `FAILURE_BASELINE` / `FAILURE_BENCHMARK` / `FAILURE_PROCESSING`

### 5.8 多机组网 (core/service_group.py)

- `build_service_plans()`：从 `deployment.instances` 规划每个实例的
  host / role / device_ids / service_port / output_dir
- `ServiceLaunchPlan` / `ServiceRuntime`：实例运行时数据类
- PD 部署：`deployment.pd_instances` 层级化编写（prefill/decode 分离），
  由 `pd_control_service.py` 提供控制面
- `run_on_runtimes_parallel()`：多主机并行执行（ThreadPoolExecutor）

### 5.9 外部服务模式 (core/external_service.py)

`external_service.enable: true` 时：
- 跳过容器创建和服务启动，仅运行 benchmark
- 对接已部署的外部推理服务（如行云部署的 xLLM）
- `validate_external_service_config()` 校验 host/port 必填

## 6. 新引擎接入规范

以接入新引擎 `foo` 为例：

1. **引擎配置** `config/foo_config.json`：
   ```json
   {
     "FOO_CONFIG": {
       "image_home": "foo/foo-ai",
       "default_image_name": "latest",
       "startup_timeout": 300,
       "benchmark_timeout": 7200
     }
   }
   ```

2. **启动脚本生成** `xtask/serv_fmk/foo_serv/generate_foo_serv.py`：
   - `generate_foo_serv_commands(task_config, engine_config, output_file_path)` → str
   - `wait_foo_serv_start(task_config, serving_wait_time)` → bool

3. **就绪检测分发** `xtask/serv_fmk/serv_common.py`：
   ```python
   elif engine == "foo":
       from xtask.serv_fmk.foo_serv.generate_foo_serv import wait_foo_serv_start
       ret = wait_foo_serv_start(task_config, serving_wait_time)
   ```

4. **调度器分发** `xtask/core/scheduler.py` `generate_commands()`：
   ```python
   elif engine_config.get("engine_type") == "foo":
       from xtask.serv_fmk.foo_serv.generate_foo_serv import generate_foo_serv_commands
       startup_cmd = generate_foo_serv_commands(task_config, engine_config, output_file_path)
   ```

5. **容器配置特化**（可选）`Json_Reader.get_container_config()`：
   为新引擎添加环境变量、设备挂载等特化逻辑。

6. **依赖准备特化**（可选）`_prepare_runtime_dependencies()`：
   为新引擎添加编译/下载逻辑分支。

## 7. 新基准测试接入规范

以接入新基准工具 `bar` 为例：

1. **脚本生成** `xtask/benchmarks/bar/generate_bar_script.py`：
   - `generate_bar_script(task_config, output_file_path)` → str（容器内执行命令）

2. **结果后处理** `xtask/benchmarks/bar/bar_postprocess.py`：
   - `bar_post_process(task_config, output_path, init_entries)` → (result, outputdir)
   - `bar_acc_post_process(task_config, output_path, init_entries)` → (result, outputdir)

3. **后处理分发** `xtask/benchmarks/base_benchmark.py`：
   ```python
   elif benchmark_type == "bar":
       from xtask.benchmarks.bar.bar_postprocess import bar_post_process
       post_processed_result, benchmark_outputdir = bar_post_process(...)
   ```

4. **调度器分发** `xtask/core/scheduler.py` `generate_benchmark_command()`：
   按 `benchmark_type` 分发到对应的脚本生成函数。

## 8. 配置文件

| 文件 | 作用 |
| --- | --- |
| `config/xTask_config.json` | 框架全局配置（SSH 主机、路径等） |
| `config/xllm_config.json` | xLLM 引擎配置（镜像、端口、超时） |
| `config/ctr_config.json` | CTR 引擎配置（编译超时、bazel 缓存） |
| `config/vllm_ascend_config.json` | vLLM Ascend 配置 |
| `config/mindie_config.json` | MindIE 配置 |
| `config/sglang_config.json` | SGLang 配置 |
| `config/ssh_hosts.example.json` | SSH 主机配置模板 |
| `config/model_owners.json` | 模型负责人映射 |

引擎配置通过 `Json_Reader.get_container_config(config_data, engine)` 加载，
键名规范：`{ENGINE}_CONFIG`（如 `XLLM_CONFIG`、`CTR_CONFIG`）。

## 9. 测试体系

- **单元测试** `tests/unit_test/test_*.py`：`python3.11 -m unittest tests.test_<module>`
- **端到端 YAML** `tests/e2e/`：各引擎的完整用例 YAML
- **case_group** `tests/case_group/`：用例分组文件
- **模板** `templates/template_tasks.xlsx`：批量用例 Excel 模板

测试约定：
- mock `ContainerManager.exec_in_container` 验证生成的命令字符串
- 不依赖真实容器/NPU/SSH
- 每个模块一个测试文件，命名 `test_<module>.py`

## 10. 关键设计决策

1. **模板生成而非预置脚本**：启动脚本和基准测试脚本均通过模板替换动态生成，
   写入 `outputs/<case_name>/` 后在容器内执行。好处：参数可追溯、可调试、
   每次运行留痕。

2. **容器内执行一切**：benchmark 和服务启动均在 Docker 容器内执行，
   宿主机只做编排。保证环境一致性，避免宿主机依赖污染。

3. **七阶段生命周期 + 短路**：TaskScheduler 将任务拆为七个独立阶段，
   前置失败自动短路，cleanup 始终执行。auto_assess 模式下可复用前四个阶段
   的 session，仅重跑 benchmark trial。

4. **引擎/基准正交分发**：`generate_commands()` 按引擎分发启动命令，
   `base_benchmark` 按 benchmark_type 分发后处理。引擎与基准测试可自由组合。

5. **NPU 守护与 HBM 等待**：benchmark 期间 NpuProcessGuard 监控进程异常；
   服务停止后等待 HBM 释放再清理容器，避免 HCCL 残留状态影响下一用例。
   CTR（CUDA）跳过此逻辑。

6. **日志目录差异**：xLLM 系引擎日志目录为 `log/`，CTR 引擎为 `logs/`
   （9n_predictor glog 配置）。清理和归档逻辑按引擎类型区分。

7. **自包含设计**（CTR）：不挂载外部仓库，proto 和业务逻辑内联到
   `protos/` 和 `templates/`，容器内 git clone + protoc 编译。
   避免宿主机依赖，保证容器内自洽。