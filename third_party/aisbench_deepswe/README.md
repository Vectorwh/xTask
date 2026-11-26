# AISBench DeepSWE (Datacurve v1.1) adapter modules

AISBench 本体是外部下载的 git 仓库（`benchmark/`，被 .gitignore 忽略），不能在
xTask 仓库内直接修改它的源码树。本目录以「叠加包」形式携带 DeepSWE 评测所需的
全部增量：

- `datasets/deepswe.py`          → 复制到 AISBench `benchmark/datasets/`
- `tasks/`（deepswe_infer/eval/utils）→ 复制到 AISBench `benchmark/tasks/deepswe/`
- `tools/deepswe_agent_config.yaml`  → 复制到 AISBench `benchmark/tools/`
- 注册行（datasets/tasks 的 `__init__.py`）由 `install.sh` 幂等追加

`tools/install_aisbench_deepswe.sh`（xTask 仓库）在 runner 安装 AISBench 之后
将本叠加包应用上去；`resolve_deepswe_aisbench`（swebench_x86_setup.py）负责
在源码树上定位 AISBench，叠加发生在同步到 runner 之后、pip 安装之前。

注意：agentica DeepSWE-Verified（`deepswe_verified`）同样需要 AISBench
`DATASET_MAPPING` 的 `deepswe_verified` 行，同样由 `install.sh` 追加。
