#!/usr/bin/env python3
"""CTR (9n_predictor) 服务生成模块。

生成 9n_predictor_server 的启动脚本并等待服务就绪。
与 xLLM 等引擎的关键差异：
- 服务端是 C++ 二进制，通过 gflags 文件配置
- 模型注册通过 dict.conf (JSON 数组) 完成
- 就绪检测通过 HTTP GET /brpc_metrics 返回 200
"""
import hashlib
import json
import logging
import os
import re
import time

import requests

# 容器内编译状态文件路径（后台编译 + 轮询模式使用）
CTR_COMPILE_LOG = "/tmp/ctr_compile.log"
CTR_COMPILE_EXIT_CODE = "/tmp/ctr_compile.exit_code"

# 支持的硬件类型
CTR_HARDWARE_TYPES = ("gpu", "npu", "cpu")


def resolve_hardware_type(config, defaults=None):
    """解析硬件类型参数，向后兼容 gpu_mode 布尔值。

    优先级：hardware_type > gpu_mode > 默认值
    - hardware_type: "gpu" / "npu" / "cpu"
    - gpu_mode: true → "gpu"，false → "cpu"（向后兼容旧配置）
    - 默认: "gpu"

    Args:
        config: 任务配置（task_config）或引擎配置
        defaults: ctr_config.json 默认值字典

    Returns:
        str: "gpu" / "npu" / "cpu"

    Raises:
        ValueError: hardware_type 值不在支持列表中
    """
    defaults = defaults if defaults is not None else _load_ctr_config_defaults()
    default_hw = str(defaults.get("hardware_type", "gpu")).lower()

    hardware_type = config.get("hardware_type")
    if hardware_type is not None:
        hardware_type = str(hardware_type).lower().strip()
        if hardware_type not in CTR_HARDWARE_TYPES:
            raise ValueError(
                f"Invalid hardware_type: {hardware_type!r}, "
                f"must be one of {CTR_HARDWARE_TYPES}"
            )
        return hardware_type

    # 向后兼容：gpu_mode 布尔值（true=GPU，false=CPU）
    if "gpu_mode" in config or "gpu_mode" in defaults:
        gpu_mode = bool(config.get("gpu_mode", defaults.get("gpu_mode", True)))
        return "gpu" if gpu_mode else "cpu"

    return default_hw


def _read_gflag_file(file_path):
    """读取 gflags 文件，返回 (params dict, lines list)。

    params dict: {param_name: (prefix, line_num)}
    gflags 文件混合使用单横线(-)和双横线(--)前缀，均需保留。
    """
    params = {}
    lines = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f.readlines()):
            lines.append(line)
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            match = re.match(r"^(-{1,2})([A-Za-z0-9_]+)=(.*)$", stripped)
            if match:
                prefix, param_name = match.group(1), match.group(2)
                params[param_name] = (prefix, line_num)
    return params, lines


def _write_gflag_file(file_path, lines):
    with open(file_path, "w", encoding="utf-8") as f:
        f.writelines(lines)


def update_gflag_file(file_path, updates, default_prefix="--"):
    """更新 gflags 文件中的参数值；不存在的参数追加到文件末尾。

    Args:
        file_path: gflags 文件路径
        updates: {param_name: new_value}
        default_prefix: 新增参数的前缀
    """
    params, lines = _read_gflag_file(file_path)
    for param_name, new_value in updates.items():
        if param_name in params:
            prefix, line_num = params[param_name]
            new_line = f"{prefix}{param_name}={new_value}"
            if "\n" in lines[line_num]:
                new_line += "\n" if lines[line_num].endswith("\n") else ""
            lines[line_num] = new_line
        else:
            lines.append(f"{default_prefix}{param_name}={new_value}\n")
    _write_gflag_file(file_path, lines)


def update_dict_conf(dict_conf_path, dict_conf_status_path, model_config):
    """写入模型注册 dict.conf 并生成 md5 校验文件。

    Args:
        dict_conf_path: dict.conf 路径
        dict_conf_status_path: dict.conf.status 路径
        model_config: 模型注册列表，如 [{"id": "model-name", "path": "/mnt/..."}]
    """
    with open(dict_conf_path, "w", encoding="utf-8") as f:
        json.dump(model_config, f, indent=2, ensure_ascii=False)

    hash_md5 = hashlib.md5()
    with open(dict_conf_path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    md5sum = hash_md5.hexdigest()

    with open(dict_conf_status_path, "w", encoding="utf-8") as f:
        f.write(f"{md5sum}  ./conf/dict.conf\n")


def _load_ctr_config_defaults():
    """加载 config/ctr_config.json 中 CTR_CONFIG 的默认值。

    task YAML 可覆盖同名键；未声明时使用 ctr_config.json 的值。
    """
    defaults = {}
    config_path = os.path.join(
        os.getcwd(), "config", "ctr_config.json"
    )
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        defaults = data.get("CTR_CONFIG", {}) or {}
    except (OSError, json.JSONDecodeError):
        logging.debug("ctr_config.json not found or invalid, using built-in defaults")
    return defaults


def _build_script_params(config):
    """构建模板替换参数。"""
    defaults = _load_ctr_config_defaults()

    hardware_type = resolve_hardware_type(config, defaults)
    port = int(
        config.get("port")
        or defaults.get("default_port", 9010)
        or 9010
    )
    model_path = config.get("model_path", "")
    served_model_name = config.get("served_model_name", "")

    device_ids = config.get("device_ids") or [0]
    if isinstance(device_ids, str):
        device_ids = [int(d) for d in device_ids.split(",") if d.strip()]
    visible_devices = ",".join(str(d) for d in device_ids)

    # ctr_home: 9n-predictor 仓库根目录（容器内路径），编译产物
    # output/bin/9n_predictor_server 在其下。默认从 ctr_config.json 读取。
    ctr_home = config.get(
        "ctr_home", defaults.get("ctr_home", "/workspace/9n-predictor")
    )

    return {
        "PORT": port,
        "MODEL_PATH": model_path,
        "MODEL_ID": served_model_name,
        "CTR_HOME": ctr_home,
        # HARDWARE_TYPE: shell 条件判断用（gpu/npu/cpu）
        "HARDWARE_TYPE": hardware_type,
        # GPU_MODEL_GFLAG: gflags 文件值，对齐 ctr-regression-test 格式
        # （大写首字母 True/False，见 gflags: --gpu_model=True）
        "GPU_MODEL_GFLAG": "True" if hardware_type == "gpu" else "False",
        # ENABLE_GE_INFER_ENGINE: NPU 推理引擎切换（npu=true，其余 false）
        "ENABLE_GE_INFER_ENGINE": "true" if hardware_type == "npu" else "false",
        "VISIBLE_DEVICES": visible_devices,
        # 编译产物目录：{ctr_home}/output/ 下含 bin/9n_predictor_server
        # 和 conf/（无 gpu_bin/cpu_bin 子目录，GPU/CPU 由编译参数 -g 决定）
        "PREDICTOR_BINS_PATH": config.get(
            "predictor_bins_path",
            defaults.get("predictor_bins_path", "output"),
        ),
    }


def generate_ctr_compile_command(config):
    """生成 9n-predictor 容器内编译命令。

    对齐 9n-predictor 开发机启动流程，在服务启动前执行：
    1. 复制 SSH 凭据到 /root/.ssh（bazel git fetch 需要）
    2. 复制 gitconfig 到 /root/.gitconfig（git 用户身份配置）
    3. export GIT_SSH_COMMAND 绕过主机密钥验证（CI 环境标准做法，
       解决 "Host key verification failed"）
    4. git config --global --add safe.directory（解决容器内 git ownership 检查）
    5. ./compile.sh -v {version} -g {gpu_flag} -n 0 -m {mode}

    SSH 凭据由 scheduler 挂载到 /mnt/host-ssh:ro（对齐 9n-predictor
    run.sh 的中转目录方案），不能直接挂到 /root/.ssh——宿主文件属主
    不是 root，OpenSSH 会报 "Bad owner or permissions"。

    编译产物已存在且 force_compile 未开启时自动跳过编译。

    Args:
        config: 任务配置（task_config），未声明的键回退 ctr_config.json

    Returns:
        编译命令字符串（可直接传入 exec_in_container）
    """
    defaults = _load_ctr_config_defaults()

    hardware_type = resolve_hardware_type(config, defaults)
    ctr_home = config.get(
        "ctr_home", defaults.get("ctr_home", "/workspace/9n-predictor")
    )
    predictor_bins_path = config.get(
        "predictor_bins_path",
        defaults.get("predictor_bins_path", "output"),
    )
    compile_version = str(
        config.get("compile_version", defaults.get("compile_version", "2.18"))
    )
    compile_mode = str(
        config.get("compile_mode", defaults.get("compile_mode", "release"))
    )
    force_compile = bool(
        config.get("force_compile", defaults.get("force_compile", False))
    )

    # 编译产物：{ctr_home}/{predictor_bins_path}/bin/9n_predictor_server
    # 无 gpu_bin/cpu_bin 子目录，GPU/CPU 由编译参数 -g 决定
    bin_file = f"{ctr_home}/{predictor_bins_path}/bin/9n_predictor_server"
    gpu_flag = 1 if hardware_type == "gpu" else 0

    # SSH 凭据复制（对齐 9n-predictor run.sh 启动脚本）：
    # /mnt/host-ssh 由 scheduler 从宿主机 ~/.ssh 挂载（:ro），
    # 复制到 /root/.ssh 并 chown/chmod 修正权限。
    ssh_setup = (
        "if [ -d /mnt/host-ssh ]; then "
        "mkdir -p /root/.ssh && "
        "cp -a /mnt/host-ssh/. /root/.ssh/ && "
        "chown -R root:root /root/.ssh && "
        "chmod 700 /root/.ssh && "
        "find /root/.ssh -type d -exec chmod 700 {} + && "
        "find /root/.ssh -type f -exec chmod 600 {} +; "
        "fi"
    )

    # gitconfig 复制：/mnt/host-gitconfig 由 scheduler 从宿主机 ~/.gitconfig
    # 挂载（:ro），复制到 /root/.gitconfig 后 safe.directory 可追加写入。
    gitconfig_setup = (
        "if [ -f /mnt/host-gitconfig ]; then "
        "cp /mnt/host-gitconfig /root/.gitconfig; "
        "fi"
    )

    # 绕过 SSH 主机密钥验证（CI 环境标准做法）：
    # "Host key verification failed" 发生在 git 服务器的 host key 不在
    # known_hosts 中。即使复制了宿主机 ~/.ssh，测试机的 known_hosts 可能
    # 没有内部 git 服务器的条目。StrictHostKeyChecking=no 让 SSH 接受
    # 任意主机密钥，UserKnownHostsFile=/dev/null 避免写入 known_hosts。
    git_ssh_setup = (
        "export GIT_SSH_COMMAND="
        "'ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null'"
    )

    # 注意：exec_in_container 会用 sh -c "..." 双引号包裹整条命令，
    # 因此内部一律使用单引号，避免 $(pwd) 等被宿主机 shell 提前展开。
    # safe.directory 直接使用 ctr_home 绝对路径，等价于 cd 后的 $(pwd)。
    # ssh_setup / gitconfig_setup / git_ssh_setup 用 ; 分隔（各自独立，
    # 互不依赖），cd/git config/compile.sh 用 && 链接（编译依赖前置步骤成功）。
    compile_cmd = (
        f"{ssh_setup}; {gitconfig_setup}; {git_ssh_setup}; "
        f"cd {ctr_home} && "
        f"git config --global --add safe.directory {ctr_home} && "
        f"./compile.sh -v {compile_version} -g {gpu_flag} -n 0 -m {compile_mode}"
    )

    force_str = "true" if force_compile else "false"
    return (
        f"if [ -f '{bin_file}' ] && [ '{force_str}' != 'true' ]; then "
        f"echo 'Predictor binary already exists at {bin_file}, skipping compilation.'; "
        f"else {compile_cmd}; fi"
    )


def generate_ctr_compile_background_command(config):
    """生成后台编译启动命令（配合 exec_in_container(detach=True) 使用）。

    bazel 编译是长时间任务（30+ 分钟），同步 exec_in_container 会因
    PIPE 缓冲导致长时间无输出（看起来 hang 住）。本命令将编译输出
    重定向到容器内日志文件，由 docker exec -d 后台执行，调用方通过
    wait_ctr_compile 轮询退出码文件获取进度和结果。

    状态文件（容器内固定路径）：
    - /tmp/ctr_compile.log       编译全量输出
    - /tmp/ctr_compile.exit_code 编译退出码（完成后写入）

    注意：\$? 需转义——exec_in_container 外层 sh -c "..." 双引号中，
    宿主机 shell 不展开 \$，原样传递给容器内 sh。
    """
    compile_cmd = generate_ctr_compile_command(config)
    return (
        f"rm -f {CTR_COMPILE_EXIT_CODE}; "
        f"{compile_cmd} > {CTR_COMPILE_LOG} 2>&1; "
        f"echo \\$? > {CTR_COMPILE_EXIT_CODE}"
    )


def check_ctr_compile_status_command():
    """生成编译状态检查命令。

    Returns:
        命令字符串；执行后 stdout 为退出码数字（已完成）或 "RUNNING"。
    """
    return f"cat {CTR_COMPILE_EXIT_CODE} 2>/dev/null || echo RUNNING"


def get_ctr_compile_log_tail_command(lines=10):
    """生成编译日志尾部读取命令。"""
    return f"tail -n {int(lines)} {CTR_COMPILE_LOG} 2>/dev/null"


def get_ctr_compile_kill_command():
    """生成编译进程终止命令（超时时使用）。"""
    return (
        "pkill -TERM -f compile.sh 2>/dev/null; "
        "pkill -TERM -f bazel 2>/dev/null; "
        "echo killed"
    )


def wait_ctr_compile(container_manager, container_name, timeout=3600,
                     poll_interval=30, log_tail_lines=10):
    """轮询等待容器内后台编译完成，实时打印日志尾部。

    解决 bazel 长时间编译无输出问题：编译通过 docker exec -d 后台执行，
    本函数每隔 poll_interval 秒检查退出码文件并打印日志尾部，让用户
    实时看到编译进度（bazel 的 "X actions running" 等）。

    Args:
        container_manager: ContainerManager 实例
        container_name: 容器名
        timeout: 总超时秒数（超时后终止编译进程）
        poll_interval: 轮询间隔秒数
        log_tail_lines: 每次打印的日志尾部行数

    Returns:
        CommandResult: success=True 表示编译成功；stdout 为日志尾部
    """
    from xtask.utils.container_manager import CommandResult

    start_time = time.time()
    check_cmd = check_ctr_compile_status_command()
    log_cmd = get_ctr_compile_log_tail_command(log_tail_lines)

    while True:
        result = container_manager.exec_in_container(
            container_name, check_cmd, timeout=30
        )
        if not result.success:
            return CommandResult(
                success=False, exit_code=-1, stdout="",
                stderr=f"compile status check failed: "
                       f"{result.stderr or result.stdout or 'unknown'}",
                execution_time=time.time() - start_time,
            )

        status = (result.stdout or "").strip()
        if status and status != "RUNNING":
            # 编译已完成，解析退出码
            try:
                exit_code = int(status)
            except ValueError:
                exit_code = -1

            log_result = container_manager.exec_in_container(
                container_name, log_cmd, timeout=30
            )
            log_tail = (
                (log_result.stdout or "").strip() if log_result.success else ""
            )

            elapsed = int(time.time() - start_time)
            if exit_code == 0:
                logging.info(
                    "9n-predictor compilation succeeded in %ds.\n%s",
                    elapsed, log_tail,
                )
            else:
                logging.error(
                    "9n-predictor compilation failed (exit code %s) "
                    "after %ds.\n%s",
                    exit_code, elapsed, log_tail,
                )
            return CommandResult(
                success=(exit_code == 0),
                exit_code=exit_code,
                stdout=log_tail,
                stderr="" if exit_code == 0
                else f"compile exit code {exit_code}",
                execution_time=time.time() - start_time,
            )

        # 仍在编译，打印进度日志
        elapsed = int(time.time() - start_time)
        log_result = container_manager.exec_in_container(
            container_name, log_cmd, timeout=30
        )
        if log_result.success and (log_result.stdout or "").strip():
            for line in log_result.stdout.strip().splitlines():
                logging.info("[compile %ds/%ds] %s", elapsed, timeout, line)
        else:
            logging.info(
                "[compile %ds/%ds] (waiting for output...)", elapsed, timeout
            )

        # 超时检查
        if elapsed >= timeout:
            logging.warning(
                "Compilation timeout after %ds, terminating...", timeout
            )
            kill_result = container_manager.exec_in_container(
                container_name, get_ctr_compile_kill_command(), timeout=30
            )
            logging.info("Kill result: %s", kill_result.stdout or "")
            return CommandResult(
                success=False, exit_code=-1, stdout="",
                stderr=f"compile timeout after {timeout}s",
                execution_time=time.time() - start_time,
            )

        time.sleep(poll_interval)


def generate_ctr_script(
    config, output_file_path, output_file="start_ctr_serv.sh"
):
    """生成 CTR 服务启动脚本。

    Returns:
        (output_file_name, container_mapped_output_path)
    """
    from xtask.utils.container_manager import path_mapping_in_container

    params = _build_script_params(config)

    template_path = os.path.join(
        "xtask/serv_fmk/ctr_serv/", "ctr_serv_template.sh"
    )
    with open(template_path, "r", encoding="utf-8") as f:
        template = f.read()

    script_content = template
    for key, value in params.items():
        script_content = script_content.replace(f"{{{key}}}", str(value))

    # 插入扩展参数（serving_extensiable_param 透传到 gflags 文件）
    # 已存在的参数用 sed 原地更新（避免与 heredoc 基础配置重复），
    # 不存在的参数追加到末尾。gflags 同 key 重复行取最后值，
    # 但重复行易造成混淆，原地更新更清晰。
    extensiable_param = config.get("serving_extensiable_param", {}) or {}
    if extensiable_param:
        extense_lines = []
        for key, value in extensiable_param.items():
            # sed 用 | 分隔符，避免值中的 / 冲突（如路径 /export/Logs）
            extense_lines.append(
                f'if grep -qE "^-{{1,2}}{key}=" "${{GFLAG_FILE}}"; then '
                f'sed -i -E "s|^-{{1,2}}{key}=.*|--{key}={value}|" '
                f'"${{GFLAG_FILE}}"; '
                f'else echo "--{key}={value}" >> "${{GFLAG_FILE}}"; fi'
            )
        extense_block = "\n".join(extense_lines)
        script_content = script_content.replace(
            "$CTR_EXTENSIABLE_GFLAGS", extense_block
        )
    else:
        script_content = script_content.replace("$CTR_EXTENSIABLE_GFLAGS\n", "")
        script_content = script_content.replace("$CTR_EXTENSIABLE_GFLAGS", "")

    os.makedirs(output_file_path, exist_ok=True)
    script_full_path = os.path.join(output_file_path, output_file)
    with open(script_full_path, "w", encoding="utf-8") as f:
        f.write(script_content)
    os.chmod(script_full_path, 0o755)
    logging.info("generate ctr script successfully: %s", script_full_path)

    return output_file, path_mapping_in_container(output_file_path)


def generate_ctr_serv_commands(
    task_config, framework_config, output_file_path=None, instance=None
):
    """生成 CTR 服务启动命令。

    Args:
        task_config: 任务 YAML 配置
        framework_config: 引擎容器配置
        output_file_path: 脚本输出目录
        instance: 预留多机实例参数（当前 CTR 仅支持单机）

    Returns:
        启动命令字符串
    """
    if instance is not None:
        logging.error(
            "CTR multi-host (deployment.instances) is not supported yet."
        )
        return ""

    if not output_file_path:
        logging.error("output_file_path is required for ctr serv commands.")
        return ""

    start_serv_script, script_path = generate_ctr_script(
        task_config, output_file_path
    )
    if not start_serv_script:
        logging.error("generate ctr serv script failed.")
        return ""

    return f"cd {script_path}; bash {start_serv_script};"


def check_ctr_serv_ready(host, port, endpoint="brpc_metrics", timeout=5):
    """检测 CTR 服务是否就绪（HTTP GET /brpc_metrics 返回 200）。

    Args:
        host: 服务主机地址
        port: 服务端口
        endpoint: 就绪探测端点
        timeout: 单次请求超时秒数

    Returns:
        bool: 服务是否就绪
    """
    url = f"http://{host}:{port}/{endpoint}"
    try:
        response = requests.get(url, timeout=timeout)
        if response.status_code == 200:
            logging.info("CTR service is ready on port %s.", port)
            return True
        logging.debug(
            "CTR service port %s returned status code %s.",
            port,
            response.status_code,
        )
        return False
    except Exception:
        return False


def wait_ctr_serv_start(
    task_config, serving_wait_time, output_file_path, log_file=None
):
    """等待 CTR 服务启动就绪。

    通过轮询 brpc_metrics 端点检测服务就绪，超时由
    serving_ready_timeout（默认 601 秒，对齐 ctr-regression-test
    的 max_launching_time）控制。

    初始等待由 scheduler 完成（调用前已 sleep serving_wait_time），
    本函数直接开始就绪探测，避免双重等待。

    Args:
        task_config: 任务配置
        serving_wait_time: 初始等待时间（秒，已由 scheduler 消耗）
        output_file_path: 输出目录（未使用，保留接口一致性）
        log_file: 日志文件（未使用，保留接口一致性）

    Returns:
        bool: 服务是否就绪
    """
    host = task_config.get("host_addr", "0.0.0.0")
    if host == "0.0.0.0":
        host = "127.0.0.1"
    port = int(task_config.get("port", 9010) or 9010)
    endpoint = task_config.get("brpc_metrics_endpoint", "brpc_metrics")
    ready_timeout = int(
        task_config.get("serving_ready_timeout")
        or task_config.get("serving_timeout")
        or 601
    )
    check_interval = int(task_config.get("ready_check_interval", 10) or 10)

    # 初始等待由 scheduler 完成（scheduler 在调用 wait_serv_start 前
    # 已 sleep serving_wait_time），此处直接开始就绪探测，避免双重等待。
    # 快速预检：服务可能已经就绪
    if check_ctr_serv_ready(host, port, endpoint):
        return True

    start_time = time.time()
    while time.time() - start_time < ready_timeout:
        if check_ctr_serv_ready(host, port, endpoint):
            logging.info("CTR service started successfully.")
            return True
        elapsed = int(time.time() - start_time)
        logging.info(
            "CTR server launching, waited %ss/%ss, retry in %ss...",
            elapsed,
            ready_timeout,
            check_interval,
        )
        time.sleep(check_interval)

    logging.error(
        "CTR service failed to start within %s seconds (port %s).",
        ready_timeout,
        port,
    )
    return False