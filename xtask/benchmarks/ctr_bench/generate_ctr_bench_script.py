#!/usr/bin/env python3
"""CTR 基准测试脚本生成模块。

生成 CTR (9n_predictor) 的基准测试脚本，在容器内执行：
1. 从 model_path 定位测试数据（TFRecord / tensor_stream.conf /
   local_scores.pbtxt / feature_spec.json）
2. 通过 gRPC 向 9n_predictor_server 发送请求
3. 精度验证：对比 local_scores 与 real_scores（分桶 diff 统计）
4. 性能测试：记录请求耗时

实现方式（不挂载、不 clone ctr-regression-test）：
- 9n_model_proto 通过 git clone 获取，容器内 protoc 编译生成 pb2。
- aipaas PredictResult / TF SequenceExample proto 内联到 protos/ 目录。
- SequenceExampleClient / PredictorClient / parse_pbtxt / data_extractor /
  score_diff 业务逻辑内联到 templates/ctr_bench_test.py.template。
- TFRecord 读取用纯 Python 实现（struct 解包），不依赖 tensorflow。
"""
import logging
import os
import shutil
from typing import Dict

from xtask.utils.container_manager import path_mapping_in_container

# 9n_model_proto git 地址（用户指定可通过 clone 获取）
_MODEL_PROTO_REPO = "git@coding.jd.com:9n_infer/9n_model_proto.git"

# 本文件所在目录
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))

# 内联 proto 文件所在目录
_PROTOS_DIR = os.path.join(_THIS_DIR, "protos")

# Python 脚本模板路径
_TEMPLATE_PATH = os.path.join(_THIS_DIR, "templates", "ctr_bench_test.py.template")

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


def _build_ctr_bench_python_script(params, output_dir_incontainer):
    """从模板生成容器内执行的 CTR 基准测试 Python 脚本。

    读取 templates/ctr_bench_test.py.template，替换占位符：
    - __OUTPUT_DIR__ / __MODEL_PATH__ / __MODEL_ID__ / __HOST_ADDR__
    - __PORT__ / __REQUEST_COUNT__ / __BATCH_SIZE__
    - __PERF_REQUEST_COUNT__ / __PERF_BATCH_SIZE__
    - __MAIN_BODY__（根据 metrics 生成 if __name__ 入口）
    """
    with open(_TEMPLATE_PATH, "r", encoding="utf-8") as f:
        content = f.read()

    content = content.replace("__OUTPUT_DIR__", repr(output_dir_incontainer))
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


def _build_shell_script(
    output_dir_incontainer,
    python_script_name,
    python_exec,
):
    """构建 shell 包装脚本。

    执行流程：
    1. SSH 凭据设置（/mnt/host-ssh → /root/.ssh，对齐 ctr_serv 方案）
    2. Python 依赖兜底（grpcio / protobuf / grpcio-tools，用 python_exec -m pip
       确保安装到同一 Python，避免 pip 与 python3 指向不同解释器）
    3. git clone 9n_model_proto（已存在则跳过）
    4. protoc 编译（9n_model_proto + 内联 proto）→ CTR_PROTO_ROOT
    5. 执行 ctr_bench_test.py
    """
    protos_src = os.path.join(output_dir_incontainer, "protos")
    proto_root = "/tmp/ctr_protos"
    model_proto_dir = "/tmp/9n_model_proto"

    lines = []
    lines.append("#!/bin/bash")
    # set -e 确保 Python 脚本异常退出时 shell 退出码非 0，
    # 避免 benchmark 实际失败但被判定为成功。
    lines.append("set -e")
    lines.append("")
    lines.append("PROTO_SRC_DIR=" + repr(protos_src))
    lines.append("MODEL_PROTO_REPO=" + repr(_MODEL_PROTO_REPO))
    lines.append("PROTO_ROOT=" + repr(proto_root))
    lines.append("MODEL_PROTO_DIR=" + repr(model_proto_dir))
    lines.append("")
    lines.append('echo "===== 开始执行 CTR 基准测试 ====="')
    lines.append("")

    # 1. SSH 凭据设置（对齐 ctr_serv / 9n-predictor run.sh 方案）：
    # /mnt/host-ssh 由 scheduler 从宿主机 ~/.ssh 挂载（:ro），
    # 复制到 /root/.ssh 并 chown/chmod 修正权限（OpenSSH 要求）。
    lines.append("# SSH 凭据设置（git clone 9n_model_proto 需要）")
    lines.append("if [ -d /mnt/host-ssh ]; then")
    lines.append("    mkdir -p /root/.ssh")
    lines.append("    cp -a /mnt/host-ssh/. /root/.ssh/")
    lines.append("    chown -R root:root /root/.ssh")
    lines.append("    chmod 700 /root/.ssh")
    lines.append("    find /root/.ssh -type d -exec chmod 700 {} +")
    lines.append("    find /root/.ssh -type f -exec chmod 600 {} +")
    lines.append("fi")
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

    # 5. 执行 Python 脚本
    lines.append("# 执行基准测试")
    lines.append('export CTR_PROTO_ROOT="$PROTO_ROOT"')
    lines.append(f"cd {output_dir_incontainer}")
    lines.append(f"{python_exec} {python_script_name}")
    lines.append("")
    lines.append('echo "===== CTR 基准测试执行完成 ====="')

    return "\n".join(lines) + "\n"


def generate_ctr_bench_script(
    task_config: Dict,
    output_file_path: str,
    output_shell_file: str = "run_ctr_test.sh",
    python_exec: str = "python3",
) -> str:
    """生成 CTR 基准测试脚本。

    Args:
        task_config: 任务配置
        output_file_path: 输出目录
        output_shell_file: 输出的 shell 文件名
        python_exec: Python 解释器路径

    Returns:
        基准测试执行命令字符串
    """
    params = _get_ctr_bench_params(task_config)
    output_file_path_incontainer = path_mapping_in_container(output_file_path)

    # 1. 复制内联 proto 文件到输出目录
    _copy_proto_files(output_file_path)

    # 2. 生成容器内执行的 Python 脚本
    python_script_content = _build_ctr_bench_python_script(
        params, output_file_path_incontainer
    )
    python_script_name = "ctr_bench_test.py"
    python_script_path = os.path.join(output_file_path, python_script_name)
    os.makedirs(output_file_path, exist_ok=True)
    with open(python_script_path, "w", encoding="utf-8") as f:
        f.write(python_script_content)

    # 3. 生成 shell 包装脚本
    shell_content = _build_shell_script(
        output_file_path_incontainer,
        python_script_name,
        python_exec,
    )
    shell_script_path = os.path.join(output_file_path, output_shell_file)
    with open(shell_script_path, "w", encoding="utf-8") as f:
        f.write(shell_content)
    os.chmod(shell_script_path, 0o755)

    shell_path_incontainer = path_mapping_in_container(shell_script_path)
    logging.info("generate ctr bench script: %s", shell_script_path)

    return f"bash {shell_path_incontainer}"