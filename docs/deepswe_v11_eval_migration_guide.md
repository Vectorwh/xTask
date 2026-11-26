# DeepSWE v1.1 自动化评测方案（完整迁移手册）

适用版本：xTask @ feature/br_develop_jeby（DeepSWE v1.1 链路）
最后验证：2026-11-22 于 83 服务器 extern api 模式全流程跑通

---

## 1. 这是什么

对 **Datacurve DeepSWE v1.1**（113 个真实软件工程任务：Python 34 / TS 35 / Go 34 / Rust 5 / JS 5，
92 个活跃开源仓库，Harbor task 格式）的 xTask 一体化自动评测：

- Agent（mini-swe-agent）在官方预构建任务镜像里交互解题
- 验证（verifier）在与 Agent 完全隔离的新容器回放 Harbor 语义
- 结果按官方 `reward` 二值规则汇总为 `resolved_rate`，报告字段与 SWE-bench 兼容

与 agentica DeepSWE-Verified（SWE-bench schema，`deepswe_verified`）互不影响。

## 2. 总体架构

```
┌────────────────────────── 控制节点 (某 NPU 服务器, 如 83) ──────────────────────────┐
│                                                                                   │
│   python main.py --case_name 41_single_aisbench_deepswe_v11_dsv4                  │
│        │                                                                          │
│        ▼                                                                          │
│   xTask 调度器                                                                    │
│     ├─ 模式A: xllm 自起服务 (28/31/41号用例: 本机16卡起 DeepSeek-V4-Flash)          │
│     ├─ 模式B: extern api  (42号用例: external_service:true,                       │
│     │        endpoint 指向已部署好的 vLLM/远程服务, xTask 不起服务,                │
│     │        AISBench 配置 url=http://<endpoint>/v1, model=<served_model_name>)   │
│     │                                                                             │
│     2. DeepSWE 任务快照同步:                                                        │
│        <依赖包>/datasets/deepswe_v11/tasks ──rsync──▶ runner ~/xtask_swe/runtime/ │
│                                                                    deepswe_v11_tasks │
│     3. AISBench 源码树同步 (排除 __pycache__):                                      │
│        <依赖包>/benchmark ──rsync──▶ runner ~/xtask_swe/runtime/benchmark          │
│     4. DeepSWE 叠加包(overlay): third_party/aisbench_deepswe +                     │
│        tools/install_aisbench_deepswe.sh ──▶ 幂等应用到 runner 上的树               │
│        (复制模块 + 字典感知插入注册行; 外部依赖包本身零改动)                        │
│     5. setup_aisbench_swe_x86.sh: 驱动容器内 pip install -e AISBench/mini-swe-agent │
└────────────────┬──────────────────────────────────────────────────────────────────┘
                 │ SSH (~/.xtask.env: 用户名/密码 或 config/ssh_hosts.json)
                 ▼
┌────────────────────── x86 Runner (如 11.87.48.253, 需 docker) ────────────────────┐
│                                                                                   │
│  ┌ 驱动容器 (image: xllm:a2-x86-cann9-main-0920, 每次)=─ AISBench(ais_bench CLI)  │
│  │   ├─ DeepSWEDataset   ── 读快照, tomllib 解析 task.toml, filter_spec 过滤      │
│  │   ├ DeepSWEInferTask  ── mini-swe-agent 循环                                   │
│  │   └ DeepSWEEvalTask   ── verifier 回放                                         │
│  └─────────────────────────────────────────────────────────────────────────────  │
│          │ docker (宿主机 daemon)                    │ docker                     │
│          ▼                                           ▼                            │
│  ┌ 任务容器 #N ───────────────── Mara─┐   ┌ 验证容器 (每任务一个, 独立)          ─┐  │
│  │ image: public.ecr.aws/d3j8x8q7/  │   │ 同 image, --network none             │  │
│  │   swe-bench-202605:<id>-v1.1      │   │ 1. docker cp tests/ + model.patch    │  │
│  │ --network none, cwd=/app          │   │ 2. bash /tests/test.sh               │  │
│  │ mini-swe-agent 与 LLM API 多轮交互 │   │ 3. grader.py prepare: 应用 patch     │  │
│  │ 结束后 git diff <base> → model.patch│  │ 4. 跑测试套件 → /logs/verifier/       │  │
│  └───────────────────────────────────┘   │    reward.json {reward:0|1,...}     │  │
│                                           └──────────────────────────────────┘  │
│  模型 API 出流量:  任务容器没有网络! agent 由驱动容器里的 litellm 进程发起,        │
│                   HTTP 指向控制节点 (xllm:18004 或 vLLM:8900) 的 OpenAI /v1       │
└────────────────────────────────────────────────────────────────────────────────┘
```

## 3. 关键设计决策（为什么这样做）

| 设计 | 原因 |
|---|---|
| **overlay 叠加包**而不是直接改 AISBench 树 | AISBench 是共享的外部 git 仓库（`xllm_test_060/benchmark`），直接改会①影响他人 ②被重装覆盖 ③不进版本控制。模块放 `third_party/aisbench_deepswe/`，安装时幂等叠加。守卫单测 `test_external_aisbench_tree_is_pristine` 保持外部树纯净 |
| **验证在独立新容器** (非复用 agent 容器) | 官方 Harbor/Pier 的 SEPARATE 语义：agent 可能把环境弄脏，验证必须在干净镜像 + 干净仓库状态下打分 |
| **model.patch 用 `git diff <base_commit>`**（不带 HEAD） | task 说明会引导 agent commit；`diff <base>`（工作树 vs base）同时覆盖“已提交”和“未提交”两种情况。实测两次坑：`diff base HEAD` 抓不到未提交改动 |
| **patch 收集放 finally** | agent 可能 Submitted、LimitsExceeded(步数尽)、异常结束——任何情况已做的工作都应被打分 |
| **agent 与验证容器都 `--network none`** | 对齐 Harbor 官方协议（防作弊、防联网），模型调用不经容器网络（见上图标程） |
| **rsync 树同步排除 `__pycache__` `*.pyc`** | 驱动容器以 root 跑 python 后会在同步树里留下 root 属主 pycache，用户态 rsync 覆盖报 EACCES（已踩两次） |
| **注册行“字典感知插入”** | AISBench 的 `__init__.py` 末尾是 PEP 562 `__dir__` 函数体，直接 `>>` 追加会产生 SyntaxError（踩过：`illegal target for annotation`），必须插在 `_TASK_CLASS_MODULES` 字典闭合前 |

## 4. 评测语义（与官方一致）

```
reward = 1  当且仅当  |f2p| > 0 且 f2p 全过 且 p2p 全过      ← 二值, 排名用
resolved_rate = Σ(reward) / N
partial = (f2p_passed + p2p_passed) / (f2p_total + p2p_total)  ← 诊断用
```
- f2p = fail-to-pass：修复前挂、修复后必须过的新增强测试（来自 task.toml `f2p_node_ids`）
- p2p = pass-to-pass：不能被破坏的存量测试
- grader.py 全部 113 任务共享同一份（md5 校验过）
- 验证输出 `/logs/verifier/reward.json`；`reward.txt=-1` 是崩溃哨兵
- 报告文件字段与 SWE-bench 对齐（`resolved_instances/total_instances/resolved_rate`），
  xTask 后处理与京me报告链路直接复用

实测成绩参考（2026-11-22, DeepSeek-V4.1-Flash on vLLM, 温度0）:
bandit-structured-nosec-directives → **F2P 69/69 全过、P2P 281/282**（差 1 个回归未通关，
reward=0）。同任务 100 步 xLLM 模式历轮多为空 patch/table flips；vLLM extern 模式本轮
产生 22KB patch 且主动 Submitted——链路鉴别力正常。

## 5. 迁移部署手册（在新服务器上从零跑通）

### 5.0 前置要求

| 节点 | 要求 |
|---|---|
| 控制节点（可兼 NPU） | aarch64 + NPU 驱动；python3≥3.9；git、rsync、docker CLI；~20GB 磁盘 |
| x86 runner | docker（≥20.10）；python3、requests；磁盘 ≥ 4GB/任务 + 历史镜像余量（113 任务≈340GB 全量；子集按需） |
| 网络 | 控制节点↔runner SSH；runner→模型服务端口连通 |

### 5.1 拉起模型服务（二选一）

**模式 B：extern api（推荐——模型怎么部署与评测解耦）**
```bash
# 任意 OpenAI 兼容服务均可：vLLM / xllm 单机 / PD 集群 / 远程商业 API
# vLLM on NPU 示例（文档: docs.vllm.ai .../DeepSeek-V4.1-Flash.html 5.1 A3 单节点）
docker run -itd --name vllm-ascend --shm-size=512g --net=host --privileged \
  --ipc=host [16× davinci 设备挂载] quay.io/ascend/vllm-ascend:v0.30.0-a3 bash
# 容器内（注意: v0.30.0 无 --no-swa-bounded-replay 参数）
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ENGINE_READY_TIMEOUT_S=36000 \
       PYTORCH_NPU_ALLOC_CONF=expandable_segments:True HCCL_BUFFSIZE=1024
vllm serve /路径/DeepSeek-V4.1-Flash-1017-w8a8 --host 0.0.0.0 --port 8900 \
  --served-model-name dsv41 --data-parallel-size 4 --tensor-parallel-size 4 \
  --enable-expert-parallel --tokenizer/reasoning/tool-call-parser deepseek_v41 \
  --enable-auto-tool-choice --safetensors-load-strategy lazy --quantization ascend \
  --block-size 128 --async-scheduling \
  --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5}' \
  --additional-config '{"ascend_compilation_config":{"enable_npugraph_ex":true,...}}'
# 自测: curl http://127.0.0.1:8900/v1/models
```

**模式 A：xTask 自起 xllm**（同历史 31/33 号用例，Neff 由 xTask 编排）

### 5.2 控制节点一次性准备

```bash
# 1) xTask 代码（含 DeepSWE 全部增强）
git clone <xTask 仓库> && cd xTask

# 2) 依赖包目录（xllm_test_060 等价物），至少需要:
#    ★ 从 CFS 拷贝前先做一次性权限修复（CFS 部分文件 640/属主他人，普通 cp -a 会漏拷）:
#      sudo find <CFS的xllm_test_060> -type f -not -perm -o+r -exec chmod o+r {} +
#      sudo find <CFS的xllm_test_060> -type d -not -perm -o+x -exec chmod o+x {} +
#      （2026-11-23 已对 9n-das-admin 的源目录修复过一次；新 CFS 副本如复现再执行）
#    <DEP>/benchmark/            ← AISBench git 树, 必须含 setup.py
#    <DEP>/datasets/deepswe_v11/tasks/  ← 官方任务快照 (fetch 工具生成)
python3 -m tools.fetch_deepswe_v11            # 自动写入 <DEP>/datasets/deepswe_v11
# 检查 <DEP> 路径   →  config/xTask_config.json: "DEPENDENCE_PACKAGE_PATH"

# 3) runner 凭据
cat > ~/.xtask.env <<'EOF'
XTASK_SSH_USER=<runner用户>
XTASK_SSH_PASS=<runner密码>
EOF
chmod 600 ~/.xtask.env
# 自测: python3 -c "from xtask.utils.host_executor import create_host_executor as f; \
#                  import sys; sys.path.insert(0,'.'); \
#                  print(f('11.87.48.253').run('hostname', timeout=30).stdout)"

# 4) runner 驱动镜像必须存在: docker pull <驱动镜像>  # 见用例 runtime_container.image
```

### 5.3 编写用例（两种模板）

```yaml
case_name: my_deepswe_v11_run
engine_type: xllm
# ── 模式 A: 自起服务 ──  删除下一行 external_service 并提供 deployment.instances
# ── 模式 B: extern api ──
external_service: true
model_path: /export/home/models/DeepSeek-V4.1-Flash-1017-w8a8   # extern 下仅作记录
served_model_name: dsv41            # 必须等于服务的 --served-model-name
metrics: acc
dataset_name: swebench
userid: 1048

benchmark:
  benchmark_type: aisbench
  acc:
    case_type: accuracy
    mode: all                       # infer+eval；可单独 infer / eval(复用preds)
    dataset: deepswe_v11
    filter_spec: '^bandit-'         # task_id 正则；空=全量113条
    step_limit: 100                 # 官方 mini-swe-agent 默认约250；100偏紧
    batch_size: 1                   # 并发任务容器数
    reuse: false                    # true 会跳过已有 preds 的任务(断点续跑)
    timeout: 86400
    generation_kwargs: {temperature: 0.0}   # 官方报告用 0.95
    runner:
      host: 11.87.48.253            # x86 runner
      docker_copy_fallback: true
      runtime_container:
        image: xllm:a2-x86-cann9-main-0920
        python: /usr/local/python3.11.15/bin/python3
        ais_bench_bin: /usr/local/python3.11.15/bin/ais_bench

deployment:
  benchmark:
    endpoint: http://<模型服务IP>:8900   # extern 模式必填（含端口的基地址）
    health_path: /health
# 模式 A 则改为 deployment.instances + master_host + serving 参数（抄 41 号用例）
```

### 5.4 运行

```bash
python3 main.py --case_name my_deepswe_v11_run
# 预期日志: "DeepSWEDataset Loaded 113 ... -> 1" → "installing" →
#          "overlay applied" → "running AISBench" → infer(eval) → Case report
```

### 5.5 取结果

```
runner: ~/xtask_swe/<case>/trial/
  predictions/deepswe/swebench_deepswe_v11.json   ← 每任务 model_patch
  results/deepswe/swebench_deepswe_v11.json        ← per_task + resolved_rate
控制节点: xTask/outputs/<case>/<ts>/              ← 自动拉回, 京me报告 pass/fail
```

## 6. 文件清单（迁移即带走）

**xTask 进 git（核心）**
| 文件 | 作用 |
|---|---|
| `third_party/aisbench_deepswe/datasets/deepswe.py` | DeepSWEDataset：扫描快照、tomllib 解析、过滤 |
| `third_party/aisbench_deepswe/tasks/{deepswe_infer,deepswe_eval,utils}.py` | infer/eval 任务与 docker 原语 |
| `third_party/aisbench_deepswe/tools/deepswe_agent_config.yaml` | agent 提示模板（cwd=/app, no-network 语义） |
| `tools/install_aisbench_deepswe.sh` | 幂等 overlay 安装器（支持 --overlay-dir） |
| `xtask/benchmarks/aisbench/swebench.py` | allow-list 增 deepswe_v11 (+deepswe_verified) |
| `xtask/benchmarks/aisbench/generate_aisbench_swe_script.py` | deepswe 分流渲染 + 快照同步入口 |
| `xtask/benchmarks/aisbench/swebench_x86_setup.py` | prepare_deepswe_tasks / _overlay_deepswe_aisbench / rsync 排除 |
| `tools/fetch_deepswe_v11.py` | 从 github datacurve-ai/deep-swe 拉快照(校验113) |
| `tests/unit_test/test_aisbench_deepswe.py` (22测) | overlay 幂等性 / 外部树纯净守卫 / reward解析 / 用例校验 |
| 用例: `.../yaml_authoring/41_single_aisbench_deepswe_v11_dsv4.yaml`（模式A）<br>`.../diagnostics/42_deepswe_v11_external_vllm_dsv41.yaml`（模式B） | 模板 |

**环境侧（不进 git，迁移时重建）**
| 项 | 来源 |
|---|---|
| `<DEP>/benchmark` | AISBench 官方 git 仓库 clone（overlay 会追加, 不要手改） |
| `<DEP>/datasets/deepswe_v11/tasks` | `python3 -m tools.fetch_deepswe_v11` |

## 7. 已踩坑速查（迁到新机大概率复现）

| 症状 | 根因 | 解 |
|---|---|---|
| rsync exit 23 `mkstemp …__pycache__ Permission denied` | 驱动容器(root)留下的 pycache | 已整改: 同步排除 `__pycache__`(代码内)；存量清一次: `docker run --rm -v <目录>:/b alpine sh -c "find /b -name __pycache__ ! -user $(id -u) -exec rm -rf {} +"` |
| `illegal target for annotation` | 注册行追加到 `__dir__` 体内 | 已整改: install 脚本字典感知插入 |
| `ImportError: DeepSWEDataset` (驱动容器内) | 旧 site-packages ais_bench 被判定"已可导入"，跳过重装 | 已整改: setup 脚本 import 检测串包含 DeepSWE 类 |
| `AISBench source not found` | 依赖包 benchmark 树缺 `setup.py` | CFS 文件 640 权限导致 `cp -a` 漏拷。**已在源头修复**（见下）：若仍遇到，对新机上的 CFS 副本执行一次 `sudo find <CFS路径> -type f -not -perm -o+r -exec chmod o+r {} +`（目录加 `o+x`），之后普通 `cp -a` 即完整 |
| docker pull 任务镜像 `connection reset` | ECR 偶发抖动 | 重试即可；重要任务可预 pull（镜像 ~3GB/个） |
| 任务容器起来后模型调用失败 | runner 访问控制节点端口不通 | `curl http://<endpoint>/v1/models` 双向自测 |
| 主进程崩后 patch 丢失 | 旧版 patch 收集在异常路径之外 | 已整改: finally 收集 |
| `--no-swa-bounded-replay` unrecognized | 文档写的 main 分支参数，v0.30.0 镜像无 | 从启动命令删除 |
| vLLM 启动挂掉 `EADDRINUSE 25101` | 上次崩溃残留进程占分布式端口 | `pkill -9 -f vllm` 后重启(下次自动随机端口) |

## 8. 运维与扩展

- **全量 113 任务**：`filter_spec` 置空即可；先做磁盘规划（镜像 4GB/任务算 340GB 级；eval 完自动删容器但镜像保留，可定期 `docker image prune`）
- **与 xLLM 模式混跑**：同一 runner 可同时服务 `deepswe_v11` 与 `verified/lite/...` 两条链路，互不干扰
- **断点续跑**：`reuse: true` 时 infer 跳过已出 preds 的任务、eval 也跳过已有 report 的任务
- **参照官方报告对齐**：GLM-5.3-Flash 系报告使用 mini-swe-agent + `temperature=0.95` + 6h 超时（ Piston 官方 harness），我们建议生产评测把 `step_limit` 提至 250、`temperature: 0.95`，对齐后再横向比较
