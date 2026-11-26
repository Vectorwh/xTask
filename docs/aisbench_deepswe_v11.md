# Datacurve DeepSWE v1.1 评测链路（AISBench）

对 GLM-5.3-Flash 等报告引用的 [Datacurve DeepSWE](https://deepswe.datacurve.ai/) v1.1 基准
（113 个任务：TS 35 / Go 34 / Python 34 / Rust 5 / JS 5，92 个仓库）的 xTask 评测支持。
与 agentica DeepSWE-Verified（`deepswe_verified`，SWE-bench schema）不同，
本链路使用 Harbor task 格式：任务镜像内 agent 工作，独立容器回放 verifier。

## 数据与快照

- 任务定义：`datacurve-ai/deep-swe` GitHub 仓库 `tasks/` 目录（task.toml、instruction.md、
  tests/、solution/）。本地快照：`<DEPENDENCE_PACKAGE_PATH>/datasets/deepswe_v11/tasks/`，
  由 `python3 -m tools.fetch_deepswe_v11 [--dest DIR]` 生成（校验 113 个任务）。
- 任务镜像：`public.ecr.aws/d3j8x8q7/swe-bench-202605:<id>-v1.1`，每个任务约 3GB，
  runner 可直连 ECR 匿名拉取；infer/eval 启动前自动检查并拉取缺失镜像。

## YAML 用法

参考 `tests/e2e/xllm/examples/yaml_authoring/41_single_aisbench_deepswe_v11_dsv4.yaml`：
`benchmark.acc.dataset: deepswe_v11`，其余字段与现有 SWE-bench 用例一致。
`filter_spec` 是 task_id 正则（非 instance_id），如 `bandit-` 匹配 3 个 Python 任务。

## 磁盘约束（重要）

113 个任务镜像共约 **340GB**。x86 runner 的 `/export/home`（Docker root）满载时，
请用 `filter_spec` 选子集评测：镜像按需拉取，eval 每任务结束即删容器。
全量评测前需先扩容/清理 Docker 存储。

## 链路行为

1. **infer**：`DeepSWEInferTask`（AISBench）为每个任务启动任务镜像容器
   （`--network none`，cwd=/app），mini-swe-agent 按任务 instruction 工作；
   提交后执行 collect hook（`git diff <base_commit> HEAD`）作为 model_patch，
   写入与 SWE-bench 兼容的 predictions JSON。
2. **eval**：`DeepSWEEvalTask` 在**独立新容器**（同镜像、no-network、按 task.toml
   资源限制）拷入 tests/ + model.patch，运行 `tests/test.sh`（共享 grader.py），
   读 `/logs/verifier/reward.json`；`reward==1` 计 resolved，汇总
   `resolved_rate` 与 SWE-bench 报告字段同名（postprocess 无需改动）。
3. **AISBench 集成方式（overlay，不修改外部源码树）**：DeepSWE 的 dataset/task
   模块在 xTask 仓库 `third_party/aisbench_deepswe/`，由
   `tools/install_aisbench_deepswe.sh` 幂等叠加到 runner 上同步后的 AISBench 树
   （复制模块 + 追加注册行），随后才执行 pip 安装。外部依赖包
   `xllm_test_060/benchmark` 与仓库内 `benchmark/ais_bench` 均保持原始状态，
   由单测守卫（`test_external_aisbench_tree_is_pristine`）。
4. agent 提示模板随 overlay 落到 AISBench 树 `benchmark/tools/deepswe_agent_config.yaml`
   （infer 任务双路解析：fork 的 config/benchmarks/deepswe.yaml 或该文件）。

## 已验证

- 官方 solution patch 端到端冒烟：`abs-module-cache-flags` → reward=1
  （F2P 20/20，P2P 3/3），verifier 语义与 Pier SEPARATE 模式一致。
- 86 个单测（test_aisbench_deepswe + test_aisbench_swebench）全过，
  现有 SWE-bench 用例零回归。

## 参考

- GLM-5.3-Flash 报告参数：temperature=0.95, top_p=1.0, timeout=6h, 400K context。
- 官方 harness 为 [Pier](https://github.com/datacurve-ai/pier)（本链路未引入，
  verifier 语义已在 AISBench 内实现）。
