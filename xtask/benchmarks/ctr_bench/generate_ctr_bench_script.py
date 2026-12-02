#!/usr/bin/env python3
"""CTR 基准测试脚本生成模块。

生成 CTR (9n_predictor) 的基准测试脚本，在 xTask 控制机本地执行：
1. 从 model_path 定位测试数据（TFRecord / tensor_stream.conf /
   local_scores.pbtxt / feature_spec.json）
2. 通过 gRPC 向 9n_predictor_server 发送请求
3. 精度验证：对比 local_scores 与 real_scores（分桶 diff 统计）
4. 性能测试：记录请求耗时
5. 流量回放：基于 Sharingan 平台回放真实流量，通过 DiffRate/Pass 判定

CTR benchmark 本质是 gRPC/HTTP 客户端测试，只需网络可达 predictor
host:port，无需在 predictor 容器内执行。本地执行消除了跨机器 SCP
下载结果文件的权限问题（容器内 root 属主文件控制机用户无法读取）。

实现方式（不挂载、不 clone ctr-regression-test）：
- 9n_model_proto 通过 git clone 获取，本地 protoc 编译生成 pb2。
- aipaas PredictResult / TF SequenceExample proto 内联到 protos/ 目录。
- SequenceExampleClient / PredictorClient / parse_pbtxt / data_extractor /
  score_diff 业务逻辑内联到 templates/ctr_bench_test.py.template。
- TFRecord 读取用纯 Python 实现（struct 解包），不依赖 tensorflow。
- 流量回放脚本内联到 templates/ctr_replay_test.py.template（纯 stdlib）。
"""
import logging
import os
import shutil
from typing import Dict

# 9n_model_proto git 地址（用户指定可通过 clone 获取）
_MODEL_PROTO_REPO = "git@coding.jd.com:9n_infer/9n_model_proto.git"

# 本文件所在目录
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))

# 内联 proto 文件所在目录
_PROTOS_DIR = os.path.join(_THIS_DIR, "protos")

# Python 脚本模板路径
_TEMPLATE_PATH = os.path.join(_THIS_DIR, "templates", "ctr_bench_test.py.template")

# replay 流量回放脚本模板路径
_REPLAY_TEMPLATE_PATH = os.path.join(
    _THIS_DIR, "templates", "ctr_replay_test.py.template"
)

# 内联 proto 文件列表（protoc 编译时按此列出）
_INLINE_PROTO_FILES = [
    "tf_sequence_example.proto",
    "aipaas_proto/types.proto",
    "aipaas_proto/tensor_shape.proto",
    "aipaas_proto/resource_handler.proto",
    "aipaas_proto/tensor.proto",
    "aipaas_proto/predict_result.proto",
]


def _get_ctr_bench_params(task_config):
    """从 task_config 提取 CTR 基准测试参数。

    allinone 部署时，根据 benchmark_target_service 从 allinone 服务列表
    中选择目标端口（9n_proxy 或 9n_predictor）。
    """
    from xtask.serv_fmk.ctr_serv.generate_ctr_serv import (
        get_ctr_benchmark_endpoint,
    )

    # allinone 模式：根据 benchmark_target_service 选择目标 host/port
    host_addr, port = get_ctr_benchmark_endpoint(task_config)

    model_path = task_config.get("model_path", "")
    model_id = task_config.get("served_model_name", "")

    benchmark = task_config.get("benchmark", {}) or {}
    acc_cfg = benchmark.get("acc", {}) or {}
    perf_cfg = benchmark.get("perf", {}) or {}

    # 精度测试参数
    request_count = int(acc_cfg.get("request_count", 100) or 100)
    batch_size = int(acc_cfg.get("batch_size", 1) or 1)

    # 性能测试参数
    perf_request_count = int(perf_cfg.get("request_count", 1000) or 1000)
    perf_batch_size = int(perf_cfg.get("batch_size", 1) or 1)
    concurrency = int(perf_cfg.get("concurrency", 1) or 1)

    # 流量回放参数：ctr_config.json 提供平台默认值，task YAML 可覆盖
    from xtask.serv_fmk.ctr_serv.generate_ctr_serv import (
        _load_ctr_config_defaults,
    )

    ctr_defaults = _load_ctr_config_defaults()
    replay_defaults = ctr_defaults.get("replay", {}) or {}
    replay_cfg = benchmark.get("replay", {}) or {}

    sharingan_url = replay_cfg.get(
        "sharingan_url", replay_defaults.get("sharingan_url", "")
    )
    replay_project = replay_cfg.get("project", "")
    traffic_signs = replay_cfg.get("traffic_signs", []) or []
    # A/B 环境 JSF 别名（Sharingan create API 必填）：
    # aalias = 基线（生产）环境别名，balias = 待测环境别名
    # 优先级：benchmark.replay 显式配置 > 对照部署 comparison.{role}.jsf_alias
    # 自动填充（comparison.enabled 时 base→aalias、stage→balias）>
    # ctr_config.json 平台默认值
    from xtask.serv_fmk.ctr_serv.generate_ctr_serv import (
        _get_comparison_config,
    )

    comp_enabled, comp_cfg = _get_comparison_config(task_config)
    # aalias（A 环境/基线）：enabled=true 时从 comparison.base.jsf_alias
    # 自动填充（自部署 base 实例）；enabled=false 时不自动填充——
    # base 即生产环境，aalias 需显式配置或用平台默认值指向生产。
    comp_base_alias = ""
    if comp_enabled:
        comp_base_alias = str(
            (comp_cfg.get("base") or {}).get("jsf_alias", "") or ""
        )
    # balias（B 环境/待测）：始终从 comparison.stage.jsf_alias 自动填充
    # （enabled=true 时 stage 为自部署待测实例；enabled=false 匿名模式
    # 时 stage 为唯一部署实例，即待测环境）。
    comp_stage_alias = str(
        (comp_cfg.get("stage") or {}).get("jsf_alias", "") or ""
    )
    replay_aalias = replay_cfg.get(
        "aalias", comp_base_alias or replay_defaults.get("aalias", "")
    )
    replay_balias = replay_cfg.get(
        "balias", comp_stage_alias or replay_defaults.get("balias", "")
    )
    replay_size = int(
        replay_cfg.get("size", replay_defaults.get("size", 100)) or 100
    )
    diff_threshold = float(
        replay_cfg.get(
            "diff_threshold",
            replay_defaults.get("diff_threshold", 0.01),
        )
    )
    replay_timeout = int(
        replay_cfg.get("timeout", replay_defaults.get("timeout", 3600))
    )
    poll_interval = int(
        replay_cfg.get(
            "poll_interval", replay_defaults.get("poll_interval", 30)
        )
    )
    # 单次 HTTP 读超时：query 为轻量查询默认 60s；create 为重操作
    # （平台准备流量/克隆 session）默认 300s，超时/网络错误自动重试
    http_timeout = int(
        replay_cfg.get(
            "http_timeout", replay_defaults.get("http_timeout", 60)
        )
    )
    create_timeout = int(
        replay_cfg.get(
            "create_timeout", replay_defaults.get("create_timeout", 300)
        )
    )
    create_retries = int(
        replay_cfg.get(
            "create_retries", replay_defaults.get("create_retries", 3)
        )
    )

    return {
        "host_addr": host_addr,
        "port": port,
        "model_path": model_path,
        "model_id": model_id,
        "request_count": request_count,
        "batch_size": batch_size,
        "perf_request_count": perf_request_count,
        "perf_batch_size": perf_batch_size,
        "concurrency": concurrency,
        "metrics": task_config.get("metrics", []),
        "sharingan_url": sharingan_url,
        "replay_project": replay_project,
        "traffic_signs": traffic_signs,
        "replay_aalias": replay_aalias,
        "replay_balias": replay_balias,
        "replay_size": replay_size,
        "diff_threshold": diff_threshold,
        "replay_timeout": replay_timeout,
        "poll_interval": poll_interval,
        "http_timeout": http_timeout,
        "create_timeout": create_timeout,
        "create_retries": create_retries,
    }


def _copy_proto_files(output_file_path):
    """将内联 proto 文件复制到输出目录的 protos/ 子目录。

    Returns:
        protos 目录的宿主机路径
    """
    protos_out = os.path.join(output_file_path, "protos")
    os.makedirs(protos_out, exist_ok=True)
    for proto_file in _INLINE_PROTO_FILES:
        src = os.path.join(_PROTOS_DIR, proto_file)
        dst = os.path.join(protos_out, proto_file)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
    return protos_out


def _build_ctr_bench_python_script(params, output_dir):
    """从模板生成控制机本地执行的 CTR 基准测试 Python 脚本。

    读取 templates/ctr_bench_test.py.template，替换占位符：
    - __OUTPUT_DIR__ / __MODEL_PATH__ / __MODEL_ID__ / __HOST_ADDR__
    - __PORT__ / __REQUEST_COUNT__ / __BATCH_SIZE__
    - __PERF_REQUEST_COUNT__ / __PERF_BATCH_SIZE__
    - __MAIN_BODY__（根据 metrics 生成 if __name__ 入口）
    """
    with open(_TEMPLATE_PATH, "r", encoding="utf-8") as f:
        content = f.read()

    content = content.replace("__OUTPUT_DIR__", repr(output_dir))
    content = content.replace("__MODEL_PATH__", repr(params["model_path"]))
    content = content.replace("__MODEL_ID__", repr(params["model_id"]))
    content = content.replace("__HOST_ADDR__", repr(params["host_addr"]))
    content = content.replace("__PORT__", str(params["port"]))
    content = content.replace("__REQUEST_COUNT__", str(params["request_count"]))
    content = content.replace("__BATCH_SIZE__", str(params["batch_size"]))
    content = content.replace(
        "__PERF_REQUEST_COUNT__", str(params["perf_request_count"])
    )
    content = content.replace("__PERF_BATCH_SIZE__", str(params["perf_batch_size"]))

    # 生成 main 入口
    main_lines = []
    if "acc" in params["metrics"]:
        main_lines.append("    acc_ok = run_acc_test()")
        main_lines.append("    if not acc_ok:")
        main_lines.append("        print('CTR accuracy test FAILED')")
        main_lines.append("        sys.exit(1)")
    if "perf" in params["metrics"]:
        main_lines.append("    run_perf_test()")
    if not params["metrics"]:
        main_lines.append("    print('No metrics specified, nothing to do.')")
    main_lines.append("    print('CTR benchmark completed.')")
    main_body = "\n".join(main_lines)
    content = content.replace("__MAIN_BODY__", main_body)

    return content


def _build_ctr_replay_python_script(params, output_dir):
    """从模板生成控制机本地执行的 CTR 流量回放 Python 脚本。

    读取 templates/ctr_replay_test.py.template，替换占位符：
    - __OUTPUT_DIR__ / __SHARINGAN_URL__ / __PROJECT__
    - __TRAFFIC_SIGNS__ / __SIZE__ / __DIFF_THRESHOLD__
    - __TIMEOUT__ / __POLL_INTERVAL__ / __AALIAS__ / __BALIAS__
    - __HTTP_TIMEOUT__ / __CREATE_TIMEOUT__ / __CREATE_RETRIES__
    """
    with open(_REPLAY_TEMPLATE_PATH, "r", encoding="utf-8") as f:
        content = f.read()

    content = content.replace("__OUTPUT_DIR__", repr(output_dir))
    content = content.replace(
        "__SHARINGAN_URL__", repr(params["sharingan_url"])
    )
    content = content.replace("__PROJECT__", repr(params["replay_project"]))
    content = content.replace(
        "__TRAFFIC_SIGNS__", repr(params["traffic_signs"])
    )
    content = content.replace(
        "__AALIAS__", repr(params["replay_aalias"])
    )
    content = content.replace(
        "__BALIAS__", repr(params["replay_balias"])
    )
    content = content.replace("__SIZE__", str(params["replay_size"]))
    content = content.replace(
        "__DIFF_THRESHOLD__", repr(params["diff_threshold"])
    )
    content = content.replace("__TIMEOUT__", str(params["replay_timeout"]))
    content = content.replace(
        "__POLL_INTERVAL__", str(params["poll_interval"])
    )
    content = content.replace("__HTTP_TIMEOUT__", str(params["http_timeout"]))
    content = content.replace(
        "__CREATE_TIMEOUT__", str(params["create_timeout"])
    )
    content = content.replace(
        "__CREATE_RETRIES__", str(params["create_retries"])
    )

    return content


def _build_shell_script(
    output_dir,
    python_script_name,
    python_exec,
    has_acc_perf=True,
    replay_script_name="",
):
    """构建 shell 包装脚本（控制机本地执行）。

    执行流程（按 metrics 条件组合）：
    - acc/perf：pip 兜底 → clone 9n_model_proto → protoc 编译
      → 执行 ctr_bench_test.py
    - replay：执行 ctr_replay_test.py（纯 stdlib，无需额外依赖）

    Args:
        output_dir: 输出目录（控制机本地路径，脚本与编译产物均落在此处）
        has_acc_perf: metrics 是否含 acc/perf（需要 proto 编译链路）
        replay_script_name: replay Python 脚本文件名，空串表示不执行 replay
    """
    lines = []
    lines.append("#!/bin/bash")
    # set -e 确保 Python 脚本异常退出时 shell 退出码非 0，
    # 避免 benchmark 实际失败但被判定为成功。
    lines.append("set -e")
    lines.append("")
    lines.append('echo "===== 开始执行 CTR 基准测试 ====="')
    lines.append("")

    if has_acc_perf:
        protos_src = os.path.join(output_dir, "protos")
        # proto 编译产物与 clone 的 repo 放在 output 目录下，
        # 避免多任务并发写 /tmp 冲突，且便于追溯。
        proto_root = os.path.join(output_dir, "ctr_protos")
        model_proto_dir = os.path.join(output_dir, "9n_model_proto")

        lines.append("PROTO_SRC_DIR=" + repr(protos_src))
        lines.append("MODEL_PROTO_REPO=" + repr(_MODEL_PROTO_REPO))
        lines.append("PROTO_ROOT=" + repr(proto_root))
        lines.append("MODEL_PROTO_DIR=" + repr(model_proto_dir))
        lines.append("")

        # 1. SSH 设置：本地执行直接使用控制机 ~/.ssh，
        # GIT_SSH_COMMAND 关闭交互式 host key 确认以支持非交互 clone。
        lines.append("# SSH 设置（git clone 9n_model_proto 需要）")
        lines.append(
            "export GIT_SSH_COMMAND="
            "'ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null'"
        )
        lines.append("")

        # 2. Python 依赖兜底
        # 使用 {python_exec} -m pip 确保包安装到执行脚本的同一条 Python，
        # 避免容器内 pip（可能指向 miniconda）与 python3（可能指向
        # /usr/bin/python3）不一致导致 ModuleNotFoundError。
        # 先用 ensurepip 兜底：系统 Python 可能未预装 pip 模块。
        lines.append("# Python 依赖兜底（CTR 镜像通常已预装）")
        lines.append(
            f"{python_exec} -m pip --version >/dev/null 2>&1 "
            f"|| {python_exec} -m ensurepip --upgrade 2>/dev/null || true"
        )
        lines.append(
            f'{python_exec} -c "import grpc" 2>/dev/null '
            f"|| {python_exec} -m pip install grpcio"
        )
        lines.append(
            f'{python_exec} -c "import google.protobuf" 2>/dev/null '
            f"|| {python_exec} -m pip install protobuf"
        )
        lines.append(
            f"{python_exec} -m grpc_tools.protoc --version >/dev/null 2>&1 "
            f"|| {python_exec} -m pip install grpcio-tools"
        )
        lines.append("")

        # 3. clone 9n_model_proto
        lines.append("# clone 9n_model_proto（已存在则跳过）")
        lines.append('if [ ! -d "$MODEL_PROTO_DIR" ]; then')
        lines.append('    echo "Cloning 9n_model_proto..."')
        lines.append(
            '    git clone --depth 1 "$MODEL_PROTO_REPO" "$MODEL_PROTO_DIR"'
        )
        lines.append("fi")
        lines.append("")

        # 4. protoc 编译
        lines.append("# protoc 编译")
        lines.append('rm -rf "$PROTO_ROOT"')
        lines.append('mkdir -p "$PROTO_ROOT"')
        lines.append("")
        lines.append("# 4a. 编译 9n_model_proto")
        lines.append('cd "$MODEL_PROTO_DIR"')
        lines.append(
            "find model_proto_9n -name '*.proto' -print0 | xargs -0 \\"
        )
        lines.append(
            f'    {python_exec} -m grpc_tools.protoc -I . \\'
        )
        lines.append(
            '    --python_out="$PROTO_ROOT" --grpc_python_out="$PROTO_ROOT"'
        )
        lines.append("")
        lines.append("# 4b. 编译内联 proto（tf_sequence_example + aipaas）")
        lines.append('cd "$PROTO_SRC_DIR"')
        lines.append(f"{python_exec} -m grpc_tools.protoc -I . \\")
        lines.append('    --python_out="$PROTO_ROOT" \\')
        proto_args = " \\\n    ".join(_INLINE_PROTO_FILES)
        lines.append("    " + proto_args)
        lines.append("")

        # 5. 执行 acc/perf Python 脚本
        lines.append("# 执行精度/性能基准测试")
        lines.append('export CTR_PROTO_ROOT="$PROTO_ROOT"')
        lines.append(f"cd {output_dir}")
        lines.append(f"{python_exec} {python_script_name}")
        lines.append("")

    if replay_script_name:
        lines.append("# 执行流量回放测试（Sharingan）")
        lines.append(f"cd {output_dir}")
        lines.append(f"{python_exec} {replay_script_name}")
        lines.append("")

    lines.append('echo "===== CTR 基准测试执行完成 ====="')

    return "\n".join(lines) + "\n"


def generate_ctr_bench_script(
    task_config: Dict,
    output_file_path: str,
    output_shell_file: str = "run_ctr_test.sh",
    python_exec: str = "python3",
) -> str:
    """生成 CTR 基准测试脚本（控制机本地执行）。

    支持 metrics 组合：
    - acc/perf：gRPC 精度/性能测试（需 proto 编译链路）
    - replay：Sharingan 流量回放（纯 HTTP，无额外依赖）
    - 混合：acc + perf + replay

    脚本内所有路径均为控制机本地路径，由 scheduler 在控制机上直接执行。

    Args:
        task_config: 任务配置
        output_file_path: 输出目录（控制机本地路径）
        output_shell_file: 输出的 shell 文件名
        python_exec: Python 解释器路径

    Returns:
        基准测试执行命令字符串（控制机本地 bash 命令）
    """
    params = _get_ctr_bench_params(task_config)
    # benchmark 在控制机本地执行，脚本内路径直接使用宿主机 output_file_path，
    # 不做容器路径映射（无需进入 predictor 容器，消除 SCP 下载权限问题）。
    metrics = params["metrics"]

    has_acc_perf = bool(set(metrics) & {"acc", "perf"})
    has_replay = "replay" in metrics

    # replay 参数校验
    replay_script_name = ""
    if has_replay:
        if not params["sharingan_url"]:
            raise ValueError(
                "CTR replay requires sharingan_url "
                "(set benchmark.replay.sharingan_url or ctr_config.json)"
            )
        if not params["replay_project"]:
            raise ValueError(
                "CTR replay requires project (set benchmark.replay.project)"
            )
        if not params["traffic_signs"]:
            raise ValueError(
                "CTR replay requires traffic_signs "
                "(set benchmark.replay.traffic_signs)"
            )
        if not params["replay_aalias"]:
            raise ValueError(
                "CTR replay requires aalias (A 环境 JSF 别名，基线/生产)"
                " - set benchmark.replay.aalias,"
                " comparison.base.jsf_alias (对照部署自动填充),"
                " or ctr_config.json replay.aalias"
            )
        if not params["replay_balias"]:
            raise ValueError(
                "CTR replay requires balias (B 环境 JSF 别名，待测)"
                " - set benchmark.replay.balias,"
                " comparison.stage.jsf_alias (对照部署自动填充),"
                " or ctr_config.json replay.balias"
            )

    os.makedirs(output_file_path, exist_ok=True)

    # 1. acc/perf：复制内联 proto 文件 + 生成 Python 脚本
    python_script_name = ""
    if has_acc_perf:
        _copy_proto_files(output_file_path)
        python_script_content = _build_ctr_bench_python_script(
            params, output_file_path
        )
        python_script_name = "ctr_bench_test.py"
        python_script_path = os.path.join(output_file_path, python_script_name)
        with open(python_script_path, "w", encoding="utf-8") as f:
            f.write(python_script_content)

    # 2. replay：生成流量回放 Python 脚本
    if has_replay:
        replay_script_content = _build_ctr_replay_python_script(
            params, output_file_path
        )
        replay_script_name = "ctr_replay_test.py"
        replay_script_path = os.path.join(output_file_path, replay_script_name)
        with open(replay_script_path, "w", encoding="utf-8") as f:
            f.write(replay_script_content)

    # 3. 生成 shell 包装脚本
    shell_content = _build_shell_script(
        output_file_path,
        python_script_name,
        python_exec,
        has_acc_perf=has_acc_perf,
        replay_script_name=replay_script_name,
    )
    shell_script_path = os.path.join(output_file_path, output_shell_file)
    with open(shell_script_path, "w", encoding="utf-8") as f:
        f.write(shell_content)
    os.chmod(shell_script_path, 0o755)

    logging.info("generate ctr bench script: %s", shell_script_path)

    return f"bash {shell_script_path}"