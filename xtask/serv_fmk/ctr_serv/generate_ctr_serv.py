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


def resolve_ctr_image_name(config, defaults=None):
    """按 hardware_type 从顶层配置解析镜像名。

    所有 CTR allinone 服务统一使用按 hardware_type 选择的镜像，
    各服务 image_name 在配置中留空，由本函数根据 hardware_type
    从顶层 gpu_image_name / cpu_image_name / npu_image_name 选择。

    Args:
        config: 任务配置（task_config）或引擎配置
        defaults: ctr_config.json 默认值字典

    Returns:
        str: 对应硬件类型的镜像名
    """
    defaults = defaults if defaults is not None else _load_ctr_config_defaults()
    hardware_type = resolve_hardware_type(config, defaults)
    image_key = f"{hardware_type}_image_name"
    image_name = defaults.get(image_key) or ""
    if not image_name:
        raise ValueError(
            f"ctr_config.json missing '{image_key}' for hardware_type "
            f"'{hardware_type}'"
        )
    return image_name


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


def get_allinone_services(config, defaults=None):
    """解析 allinone 服务列表，过滤可选服务，展开分片。

    CTR allinone 部署在同一宿主机上以独立容器运行 9n_predictor、
    9n_proxy、9n_featureserver、9n_remoteps 等服务。所有服务统一
    使用按 hardware_type 选择的镜像，需分别配置端口和启动参数。

    optional=true 的服务（如 9n_remoteps）由 task YAML 通过 enable_key
    控制是否部署，缺省不部署。

    分片展开（shard_count > 1）：
    - 每个分片生成独立的服务条目，name 为 ``{base_name}-{shard_index}``
    - 端口从 base_port 起递增：base_port + shard_index
    - startup_command 中的 ``{shard_index}`` / ``{shard_count}`` 占位符
      替换为实际值
    - 展开后各条目附带 shard_index / shard_count / base_name 字段

    Args:
        config: 任务配置（task_config）
        defaults: ctr_config.json 默认值字典

    Returns:
        list[dict]: 启用的服务列表（分片已展开），每项含
        name/image_name/port/startup_command/ready_endpoint/
        gpus/shm_size/optional/shard_index/shard_count/base_name

    Raises:
        ValueError: 服务 name 或 port 重复
    """
    defaults = defaults if defaults is not None else _load_ctr_config_defaults()
    services = defaults.get("allinone_services") or []

    # task YAML 可通过 allinone_services 覆盖默认服务列表
    task_services = config.get("allinone_services")
    if task_services:
        services = task_services

    enabled = []
    for svc in services:
        svc = dict(svc)  # shallow copy，避免修改默认配置
        if svc.get("optional"):
            enable_key = svc.get("enable_key") or f"enable_{svc.get('name', '')}"
            if not config.get(enable_key, False):
                logging.info(
                    "CTR allinone: optional service %s skipped "
                    "(%s not enabled in task config)",
                    svc.get("name"), enable_key,
                )
                continue
        enabled.append(svc)

    # 分片展开：shard_count > 1 的服务按分片数生成多个条目
    expanded = []
    for svc in enabled:
        shard_count = int(svc.get("shard_count", 1) or 1)
        base_name = svc.get("name", "")
        base_port = int(svc.get("port", 9010))
        startup_tpl = svc.get("startup_command", "")

        if shard_count <= 1:
            svc.setdefault("shard_index", 0)
            svc.setdefault("shard_count", 1)
            svc.setdefault("base_name", base_name)
            expanded.append(svc)
            continue

        logging.info(
            "CTR allinone: expanding service %s into %d shards "
            "(ports %d-%d)",
            base_name, shard_count, base_port, base_port + shard_count - 1,
        )
        for idx in range(shard_count):
            shard = dict(svc)
            shard["name"] = f"{base_name}-{idx}"
            shard["port"] = base_port + idx
            shard["shard_index"] = idx
            shard["shard_count"] = shard_count
            shard["base_name"] = base_name
            if startup_tpl:
                # 同 generate_ctr_script：负向断言避免误替换 ${shard_index}
                expanded_cmd = re.sub(
                    r"(?<!\$)\{shard_index\}", str(idx), startup_tpl
                )
                expanded_cmd = re.sub(
                    r"(?<!\$)\{shard_count\}", str(shard_count), expanded_cmd
                )
                shard["startup_command"] = expanded_cmd
            expanded.append(shard)

    # 校验 name/port 唯一性（展开后）
    names = [s.get("name", "") for s in expanded]
    ports = [s.get("port") for s in expanded]
    if len(names) != len(set(names)):
        raise ValueError(
            f"Duplicate service names in allinone_services: {names}"
        )
    if len(ports) != len(set(ports)):
        raise ValueError(
            f"Duplicate service ports in allinone_services: {ports}"
        )

    # 所有 CTR 服务统一按 hardware_type 从顶层 gpu_image_name /
    # cpu_image_name / npu_image_name 选择镜像，不再按服务细分。
    # 服务级 image_name 非空时优先使用（向后兼容显式覆盖）。
    for svc in expanded:
        if not svc.get("image_name"):
            svc["image_name"] = resolve_ctr_image_name(config, defaults)

    return expanded


def get_ctr_benchmark_endpoint(config, defaults=None):
    """根据 benchmark_target_service 返回 benchmark 请求目标 (host, port)。

    CTR allinone 部署支持将 benchmark 请求发到 9n_proxy（经代理转发）
    或直连 9n_predictor，由 benchmark_target_service 配置控制。

    若目标服务被分片展开（name 变为 ``{base}-{idx}``），回退到首个
    分片 ``{target}-0`` 的端口。

    Args:
        config: 任务配置（task_config）
        defaults: ctr_config.json 默认值字典

    Returns:
        (host, port) 元组
    """
    defaults = defaults if defaults is not None else _load_ctr_config_defaults()
    target = (
        config.get("benchmark_target_service")
        or defaults.get("benchmark_target_service", "9n_predictor")
    )

    host = config.get("host_addr", "127.0.0.1")
    if host in ("0.0.0.0", None, ""):
        host = "127.0.0.1"

    services = get_allinone_services(config, defaults)

    # 1. 精确匹配服务名
    for svc in services:
        if svc.get("name") == target:
            return host, int(svc.get("port", 9010))

    # 2. 分片服务回退：目标被展开为 {target}-{idx}，取首个分片
    first_shard_name = f"{target}-0"
    for svc in services:
        if svc.get("name") == first_shard_name:
            logging.warning(
                "benchmark_target_service %r is sharded, "
                "using first shard %s (port %s)",
                target, first_shard_name, svc.get("port"),
            )
            return host, int(svc.get("port", 9010))

    # 3. 回退到 9n_predictor
    logging.warning(
        "benchmark_target_service %r not in enabled services, "
        "falling back to 9n_predictor", target,
    )
    for svc in services:
        if svc.get("name") == "9n_predictor":
            return host, int(svc.get("port", 9010))

    return host, int(config.get("port", 9010) or 9010)


# 各服务的二进制相对路径（相对于 service_home）
# 发布包解压后为扁平结构：bin/ + conf/ + lib/ 在 service_home 下
CTR_SERVICE_BINARY_PATHS = {
    "9n_predictor": "bin/9n_predictor_server",
    "9n_proxy": "bin/9n_proxy_server",
    "9n_featureserver": "bin/onefs",
    "9n_remoteps": "bin/9n_remoteps",
}

# 各服务的 home 目录配置键（ctr_config.json / task YAML 中）
CTR_SERVICE_HOME_KEYS = {
    "9n_predictor": "ctr_home",
    "9n_proxy": "proxy_home",
    "9n_featureserver": "featureserver_home",
    "9n_remoteps": "remoteps_home",
}


def _get_service_download_url(config, svc, defaults=None):
    """解析服务的发布包下载 URL。

    优先级：task YAML 的 {base_name}_download_url > 服务定义中的 download_url。
    支持 task YAML 便捷覆盖，无需重写整个 allinone_services 列表。

    Args:
        config: 任务配置（task_config）
        svc: 服务条目 dict
        defaults: ctr_config.json 默认值字典

    Returns:
        str: 下载 URL，空字符串表示不下载
    """
    base_name = svc.get("base_name", svc.get("name", ""))

    # task YAML 便捷覆盖：{base_name}_download_url
    override_key = f"{base_name}_download_url"
    override_url = config.get(override_key)
    if override_url is not None:
        return str(override_url).strip()

    # 服务定义中的 download_url（ctr_config.json 或 task YAML 的 allinone_services）
    return str(svc.get("download_url", "") or "").strip()


def _get_service_home(config, svc, defaults=None):
    """解析服务的 home 目录路径。

    Args:
        config: 任务配置（task_config）
        svc: 服务条目 dict
        defaults: ctr_config.json 默认值字典

    Returns:
        str: 服务 home 目录绝对路径（容器内）
    """
    if defaults is None:
        defaults = _load_ctr_config_defaults()
    base_name = svc.get("base_name", svc.get("name", ""))
    home_key = CTR_SERVICE_HOME_KEYS.get(base_name, f"{base_name}_home")
    default_home = defaults.get(home_key, f"/workspace/{base_name}")
    return config.get(home_key, default_home)


def generate_ctr_download_command(config, svc, defaults=None):
    """生成 CTR 服务发布包下载+解压命令。

    下载 .tgz 发布包到服务 home 目录并解压，替代镜像预置二进制。
    幂等设计：二进制已存在时跳过下载。

    发布包结构约定：解压后在 service_home 下生成 bin/、conf/、lib/ 等
    目录（扁平结构），二进制位于 {service_home}/{binary_rel_path}。

    Args:
        config: 任务配置（task_config）
        svc: 服务条目 dict（含 name/base_name 等）
        defaults: ctr_config.json 默认值字典

    Returns:
        str: 下载命令字符串；download_url 为空时返回空字符串
    """
    if defaults is None:
        defaults = _load_ctr_config_defaults()

    download_url = _get_service_download_url(config, svc, defaults)
    if not download_url:
        return ""

    base_name = svc.get("base_name", svc.get("name", ""))
    service_home = _get_service_home(config, svc, defaults)
    binary_rel = CTR_SERVICE_BINARY_PATHS.get(base_name, f"bin/{base_name}")
    binary_path = f"{service_home}/{binary_rel}"

    # 代理设置（内网 OSS 可能需要代理）
    https_proxy = (
        config.get("https_proxy_url")
        or defaults.get("https_proxy_url", "")
    )
    http_proxy = (
        config.get("http_proxy_url")
        or defaults.get("http_proxy_url", "")
    )
    proxy_env = ""
    if https_proxy:
        proxy_env += f"export https_proxy={https_proxy}; "
    if http_proxy:
        proxy_env += f"export http_proxy={http_proxy}; "

    tgz_path = f"/tmp/{base_name}_release.tgz"

    binary_name = binary_rel.rsplit("/", 1)[-1]

    # 扁平化处理：部分发布包解压后含顶层目录（如
    # 9n_proxy_server_R2.3.7/bin/9n_proxy_server），需将嵌套目录内容上移到
    # service_home 使二进制路径符合预期 {service_home}/{binary_rel}。
    #
    # 重要：本命令通过 exec_in_container 的 sh -c "<cmd>" 执行
    # （shell=True），因此：
    #   1. 不能使用双引号——会破坏外层 sh -c "..." 的引号配对
    #   2. 容器内 shell 变量/命令替换的 $ 必须写成 \$ ——外层
    #      double-quote 中 \$ 转义为 $，避免宿主 shell 提前展开
    #   3. find -exec 的 {} 写成 {} （f-string 中无需转义），
    #      \; 写成 \; 保持字面量
    flatten_cmd = (
        # 情况 1：二进制在嵌套目录中（pkg/bin/binary 或 pkg/binary）→
        # find 按二进制名定位，将包含目录（bin/ 的父目录或直接父目录）
        # 的全部内容上移到 service_home
        f"if [ ! -f '{binary_path}' ]; then "
        f"find {service_home} -mindepth 2 -name {binary_name} -type f "
        f"-exec sh -c 'p=\\$(dirname \\$1); "
        f"if [ \\$(basename \\$p) = bin ]; then p=\\$(dirname \\$p); fi; "
        f"mv \\$p/* {service_home}/ 2>/dev/null || true; "
        f"rmdir \\$p 2>/dev/null || true' _ {{}} \\; 2>/dev/null || true; "
        f"fi; "
        # 情况 2：二进制直接在 service_home 下（无 bin/ 目录，可能由
        # 情况 1 的 pkg/binary 结构上移产生）→ 创建 bin/ 移入
        f"if [ ! -f '{binary_path}' ] && [ -f '{service_home}/{binary_name}' ]; then "
        f"mkdir -p {service_home}/bin && mv {service_home}/{binary_name} {service_home}/bin/; "
        f"fi"
    )

    # 校验：扁平化后二进制仍不在预期路径则提前报错（列出实际目录结构
    # 辅助排查），避免延迟到启动脚本才失败。
    verify_cmd = (
        f"if [ ! -f '{binary_path}' ]; then "
        f"echo 'ERROR: binary not found at {binary_path} after extraction'; "
        f"find {service_home} -maxdepth 3 2>/dev/null | head -30; "
        f"exit 1; "
        f"fi"
    )

    # 幂等：二进制已存在则跳过；否则下载+解压+扁平化+校验+清理
    return (
        f"if [ -f '{binary_path}' ]; then "
        f"echo 'Binary already exists at {binary_path}, skipping download.'; "
        f"else "
        f"mkdir -p {service_home} && "
        f"{proxy_env}"
        f"wget --no-verbose -O {tgz_path} '{download_url}' && "
        f"cd {service_home} && "
        f"tar xzf {tgz_path} && "
        f"rm -f {tgz_path} && "
        f"{flatten_cmd} && "
        f"{verify_cmd} && "
        f"echo 'Downloaded and extracted {download_url} to {service_home}'; "
        f"fi"
    )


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

    # ctr_home: 9n-predictor 发布包根目录（容器内路径），解压后
    # bin/9n_predictor_server 在其下。默认从 ctr_config.json 读取。
    ctr_home = config.get(
        "ctr_home", defaults.get("ctr_home", "/workspace/9n-predictor")
    )

    # predictor_bins_path: 发布包解压到 ctr_home 下，bin/ 直接在其下，
    # 默认为空串。用户可通过 task YAML 的 predictor_bins_path 显式覆盖。
    if "predictor_bins_path" in config:
        predictor_bins_path = config.get("predictor_bins_path")
    else:
        predictor_bins_path = defaults.get("predictor_bins_path", "")

    # 完整二进制目录：predictor_bins_path 为空时直接用 ctr_home（无尾部斜杠）
    if predictor_bins_path:
        bin_path = "{}/{}".format(ctr_home, predictor_bins_path)
    else:
        bin_path = ctr_home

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
        # 发布包解压目录：二进制在 {bin_path}/bin/9n_predictor_server
        "PREDICTOR_BINS_PATH": predictor_bins_path,
        "BIN_PATH": bin_path,
    }


def _build_service_script_params(config, svc, defaults=None):
    """构建非 predictor 服务的模板替换参数（按服务 base_name 分发）。

    predictor 使用 _build_script_params（含 MODEL_PATH/HARDWARE_TYPE 等），
    其余服务（proxy/featureserver/remoteps）的占位符集不同，按需构建。

    所有服务均包含分片参数 SHARD_INDEX/SHARD_COUNT（从 svc 的
    shard_index/shard_count 字段读取，由 get_allinone_services 分片
    展开后填充），供模板中的 -ps_id/-ps_count 等分片 gflags 使用。

    Args:
        config: 任务配置（task_config）
        svc: 单个服务条目（allinone_services 展开后的 dict）
        defaults: ctr_config.json 默认值字典

    Returns:
        dict: 模板占位符参数
    """
    if defaults is None:
        defaults = _load_ctr_config_defaults()
    base_name = svc.get("base_name", svc.get("name", ""))
    port = int(svc.get("port", 9010))

    params = {
        "PORT": port,
        "SHARD_INDEX": int(svc.get("shard_index", 0)),
        "SHARD_COUNT": int(svc.get("shard_count", 1)),
    }

    if base_name == "9n_proxy":
        params["PROXY_HOME"] = config.get(
            "proxy_home", defaults.get("proxy_home", "/workspace/9n_proxy")
        )
        # MODEL_ID: routing.json/timeout.json 中模型路由的目标模型名，
        # 与 predictor 的 dict.conf 模型 ID 保持一致
        params["MODEL_ID"] = config.get(
            "served_model_name", config.get("model_id", "")
        )
    elif base_name == "9n_featureserver":
        params["FEATURESERVER_HOME"] = config.get(
            "featureserver_home",
            defaults.get("featureserver_home", "/workspace/9n_feature_server"),
        )
    elif base_name == "9n_remoteps":
        params["REMOTEPS_HOME"] = config.get(
            "remoteps_home",
            defaults.get("remoteps_home", "/workspace/9n_remoteps"),
        )

    return params


def generate_ctr_script(
    config, output_file_path, output_file="start_ctr_serv.sh",
    template_name="ctr_predictor_template.sh", params=None,
    extensiable_param=None,
):
    """生成 CTR 服务启动脚本。

    Args:
        config: 任务配置
        output_file_path: 脚本输出目录
        output_file: 输出脚本文件名
        template_name: 模板文件名（位于 xtask/serv_fmk/ctr_serv/）
        params: 模板占位符参数字典；None 时用 _build_script_params 构建
        extensiable_param: gflags 扩展参数字典；None 时从 config 的
            serving_extensiable_param 读取

    Returns:
        (output_file_name, container_mapped_output_path)
    """
    from xtask.utils.container_manager import path_mapping_in_container

    if params is None:
        params = _build_script_params(config)
    if extensiable_param is None:
        extensiable_param = config.get("serving_extensiable_param", {}) or {}

    template_path = os.path.join(
        "xtask/serv_fmk/ctr_serv/", template_name
    )
    with open(template_path, "r", encoding="utf-8") as f:
        template = f.read()

    script_content = template
    for key, value in params.items():
        # 用负向断言避免误替换 shell 变量 ${VAR} 中的 {VAR}：
        # 模板中 PROXY_BIN="${PROXY_HOME}/bin/..." 的 {PROXY_HOME} 是 shell
        # 变量引用，不应被 Python 占位符替换（否则 $ 残留导致路径错误）。
        script_content = re.sub(
            rf"(?<!\$)\{{{re.escape(key)}\}}", lambda m: str(value), script_content
        )

    # 插入扩展参数（serving_extensiable_param 透传到 gflags 文件）
    # 已存在的参数用 sed 原地更新（避免与 heredoc 基础配置重复），
    # 不存在的参数追加到末尾。gflags 同 key 重复行取最后值，
    # 但重复行易造成混淆，原地更新更清晰。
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
    """生成 CTR allinone 各服务启动命令。

    CTR allinone 部署在同一宿主机上以独立容器运行多个服务：
    - 9n_predictor: 下载发布包（download_url）+ predictor 模板脚本启动
    - 9n_proxy: 模板脚本启动（script_template，gflags heredoc + nohup），
      可选下载发布包（download_url）
    - 9n_featureserver / 9n_remoteps: 使用配置的 startup_command 或
      script_template，可选下载发布包（download_url）

    发布包下载（download_url 非空）：
    - 生成 download_cmd 字段，由 scheduler 在服务启动前执行
    - 各服务二进制路径由 CTR_SERVICE_BINARY_PATHS 映射

    扩展参数（gflags 覆盖）按服务隔离：
    - predictor: serving_extensiable_param（向后兼容）
    - 其余模板服务: {base_name}_extensiable_param（如 9n_proxy_extensiable_param）

    Args:
        task_config: 任务 YAML 配置
        framework_config: 引擎容器配置
        output_file_path: 脚本输出目录
        instance: 预留多机实例参数（当前 CTR 仅支持单机）

    Returns:
        list[dict]: 各服务启动信息，每项含:
            - name: 服务名
            - startup_cmd: 启动命令字符串
            - download_cmd: 发布包下载命令字符串（无下载 URL 时为空字符串）
            - port: 服务端口
            - ready_endpoint: 就绪探测端点
            - image_name: 容器镜像名

    注：gpus/shm_size 由各服务 allinone_services 条目定义，
    scheduler 在 _prepare_ctr_allinone_containers 中直接从 svc dict
    读取并构建容器配置，不经过本函数返回值透传。
    """
    if instance is not None:
        logging.error(
            "CTR multi-host (deployment.instances) is not supported yet."
        )
        return []

    if not output_file_path:
        logging.error("output_file_path is required for ctr serv commands.")
        return []

    defaults = _load_ctr_config_defaults()
    services = get_allinone_services(task_config, defaults)
    if not services:
        logging.error("No CTR allinone services configured.")
        return []

    commands = []
    for svc in services:
        name = svc.get("name", "")
        startup_command = svc.get("startup_command", "")
        script_template = svc.get("script_template", "")

        if svc.get("base_name", name) == "9n_predictor" and not startup_command:
            # predictor 服务：使用 predictor 模板生成启动脚本
            start_serv_script, script_path = generate_ctr_script(
                task_config, output_file_path,
                output_file=f"start_ctr_{name}.sh",
            )
            if not start_serv_script:
                logging.error(
                    "generate ctr script failed for service %s.", name
                )
                return []
            startup_cmd = f"cd {script_path}; bash {start_serv_script};"
        elif script_template:
            # 模板服务（如 proxy）：使用指定模板生成启动脚本
            # 扩展参数按服务隔离：{base_name}_extensiable_param
            base_name = svc.get("base_name", name)
            ext_param_key = f"{base_name}_extensiable_param"
            extensiable_param = task_config.get(ext_param_key) or {}

            params = _build_service_script_params(task_config, svc)
            start_serv_script, script_path = generate_ctr_script(
                task_config, output_file_path,
                output_file=f"start_ctr_{name}.sh",
                template_name=script_template,
                params=params,
                extensiable_param=extensiable_param,
            )
            if not start_serv_script:
                logging.error(
                    "generate ctr script failed for service %s "
                    "(template %s).", name, script_template,
                )
                return []
            startup_cmd = f"cd {script_path}; bash {start_serv_script};"
        elif startup_command:
            startup_cmd = startup_command
        else:
            logging.error(
                "Service %s has no startup_command or "
                "script_template.", name
            )
            return []

        # 发布包下载命令（download_url 为空时返回空字符串，不下载）
        download_cmd = generate_ctr_download_command(
            task_config, svc, defaults
        )

        commands.append({
            "name": name,
            "startup_cmd": startup_cmd,
            "download_cmd": download_cmd,
            "port": int(svc.get("port", 9010)),
            "ready_endpoint": svc.get("ready_endpoint", "brpc_metrics"),
            "image_name": svc.get("image_name", ""),
        })

    return commands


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
    """等待 CTR allinone 所有服务启动就绪。

    遍历所有启用的服务，依次轮询各自端口的就绪探测端点。
    所有服务就绪才返回 True。

    初始等待由 scheduler 完成（调用前已 sleep serving_wait_time），
    本函数直接开始就绪探测，避免双重等待。

    Args:
        task_config: 任务配置
        serving_wait_time: 初始等待时间（秒，已由 scheduler 消耗）
        output_file_path: 输出目录（未使用，保留接口一致性）
        log_file: 日志文件（未使用，保留接口一致性）

    Returns:
        bool: 所有服务是否就绪
    """
    services = get_allinone_services(task_config)
    if not services:
        logging.error("No CTR allinone services to wait for.")
        return False

    host = task_config.get("host_addr", "0.0.0.0")
    if host == "0.0.0.0":
        host = "127.0.0.1"
    ready_timeout = int(
        task_config.get("serving_ready_timeout")
        or task_config.get("serving_timeout")
        or 601
    )
    check_interval = int(task_config.get("ready_check_interval", 10) or 10)

    # 依次等待每个服务就绪
    for svc in services:
        name = svc.get("name", "")
        port = int(svc.get("port", 9010))
        endpoint = svc.get("ready_endpoint", "brpc_metrics")

        logging.info("Waiting for CTR service %s on port %s...", name, port)

        # 快速预检：服务可能已经就绪
        if check_ctr_serv_ready(host, port, endpoint):
            logging.info("CTR service %s is ready.", name)
            continue

        start_time = time.time()
        ready = False
        while time.time() - start_time < ready_timeout:
            if check_ctr_serv_ready(host, port, endpoint):
                logging.info("CTR service %s started successfully.", name)
                ready = True
                break
            elapsed = int(time.time() - start_time)
            logging.info(
                "CTR service %s launching, waited %ss/%ss, retry in %ss...",
                name, elapsed, ready_timeout, check_interval,
            )
            time.sleep(check_interval)

        if not ready:
            logging.error(
                "CTR service %s failed to start within %s seconds (port %s).",
                name, ready_timeout, port,
            )
            return False

    logging.info("All CTR allinone services are ready.")
    return True