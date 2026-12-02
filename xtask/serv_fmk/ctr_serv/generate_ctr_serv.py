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

    仅 9n_predictor 使用按 hardware_type 选择的镜像（predictor 是唯一
    依赖 NPU/GPU 运行时的服务）；其余服务（9n_proxy / 9n_featureserver /
    9n_remoteps）始终使用 cpu_image_name。各服务 image_name 在配置中
    留空时由本函数根据 hardware_type 从顶层 gpu_image_name /
    cpu_image_name / npu_image_name 选择。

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


# ---------------------------------------------------------------------------
# base/stage 对照部署（comparison）
# ---------------------------------------------------------------------------
# 对照部署角色：base=生产最新 release，stage=开发态版本
COMPARISON_ROLES = ("base", "stage")

# comparison.{role} 中支持按实例覆盖的字段（展开时透传到 svc 条目，
# 下游函数按 instance_role 从条目读取）
COMPARISON_ROLE_FIELDS = (
    "model_path", "device_ids", "jsf_alias", "download_url",
    "business_domain", "model_id", "model_version", "host",
)


def _get_comparison_config(config):
    """解析 comparison 配置块。

    task YAML 新增 comparison 块启用 base/stage 对照部署：
    ::
        comparison:
          enabled: true
          base:
            model_path: /mnt/cfs/.../v6-online_ps
            jsf_alias: pred-...-v6-2-test
            device_ids: 0
            port: 9010
          stage:
            model_path: /mnt/cfs/.../v6-dev_ps
            jsf_alias: pred-...-v6-2-stage-test
            device_ids: 1
            port: 9011
          remoteps_mode: shared   # shared（默认）/ separate

    Args:
        config: 任务配置（task_config）

    Returns:
        tuple: (enabled, comparison_dict)
        - enabled: bool，comparison.enabled 是否为 true
        - comparison_dict: comparison 块字典（未配置时为空 dict）
    """
    comparison = config.get("comparison") or {}
    if not isinstance(comparison, dict):
        return False, {}
    enabled = bool(comparison.get("enabled", False))
    return enabled, comparison


def _resolve_comparison_remoteps_mode(comparison_cfg):
    """解析 comparison.remoteps_mode。

    - shared（默认）：base/stage predictor 共享同一 remoteps 集群
    - separate：remoteps 也展开为 base/stage 两个实例，各自
      PS_JSF_PREFIX / business_domain 独立，jimdb 版本指针分别写入
    """
    mode = str(comparison_cfg.get("remoteps_mode", "shared") or "shared")
    mode = mode.strip().lower()
    if mode not in ("shared", "separate"):
        logging.warning(
            "comparison.remoteps_mode %r invalid, falling back to 'shared'",
            comparison_cfg.get("remoteps_mode"),
        )
        return "shared"
    return mode


def _expand_comparison_instances(
    svc, comparison_cfg, force_single=True, port_increment=1
):
    """将服务条目按 comparison 配置展开为 base/stage 两个实例。

    comparison 启用时，9n_predictor 展开为 9n_predictor-base /
    9n_predictor-stage（remoteps_mode=separate 时 9n_remoteps 同理）。

    展开后的每个条目：
    - name 加 -{role} 后缀，附带 instance_role 字段
    - comparison.{role} 中的 port/model_path/device_ids/jsf_alias/
      download_url/business_domain/model_id/model_version/host 透传到
      条目（下游函数按 instance_role 从条目读取，无需重复解析）
    - port 未配置时按 base_port + idx * port_increment 递增
      （force_single=True 时 port_increment=1：base=+0, stage=+1；
      force_single=False 时 port_increment=shard_count：多分片角色
      端口区间不重叠，如 shard_count=2 时 base=+0, stage=+2，
      分片展开后 base 8110-8111 / stage 8112-8113）
    - force_single=True 时强制单实例（predictor 不支持分片，始终
      单实例）；force_single=False 时保留原 svc 的 shard_count，由
      get_allinone_services 分片展开循环按 9n_remoteps_shard_count /
      服务条目 shard_count 解析实际分片数（remoteps separate 模式
      支持多分片）

    Args:
        svc: 原始服务条目 dict
        comparison_cfg: comparison 配置块
        force_single: True=强制单实例（predictor 不支持分片），
            False=允许分片（remoteps separate 模式）
        port_increment: 角色端口递增步长。force_single=False 时传
            解析后的 shard_count，确保多分片角色端口区间不重叠；
            默认 1（单实例角色递增）

    Returns:
        list[dict]: 展开后的 base/stage 两个条目
    """
    base_name = svc.get("name", "")
    base_port = int(svc.get("port", 9010))

    expanded = []
    for idx, role in enumerate(COMPARISON_ROLES):
        cfg = comparison_cfg.get(role) or {}
        if not isinstance(cfg, dict):
            cfg = {}
        instance = dict(svc)  # shallow copy
        instance["name"] = f"{base_name}-{role}"
        instance["instance_role"] = role
        # port: comparison.{role}.port > base_port + idx * port_increment
        role_port = cfg.get("port")
        instance["port"] = (
            int(role_port) if role_port
            else base_port + idx * port_increment
        )
        # comparison.{role} 字段透传到条目
        for key in COMPARISON_ROLE_FIELDS:
            if key in cfg and cfg[key] is not None:
                instance[key] = cfg[key]
        if force_single:
            # predictor 不支持分片，对照实例强制单实例
            instance["shard_count"] = 1
            instance["shard_index"] = 0
        # else: remoteps separate 模式保留原 svc shard_count，由分片
        # 展开循环解析（9n_remoteps_shard_count override / 服务条目值），
        # 未配置时默认单实例（shard_count<=1 分支 setdefault）
        instance["base_name"] = base_name
        expanded.append(instance)
    return expanded


def _expand_anonymous_stage_instance(svc, comparison_cfg):
    """enabled=false 时只展开 stage 单实例（匿名角色，不带后缀）。

    comparison.enabled=false 但配置了 comparison.stage 时，只部署
    stage 实例：实例名保持原样（9n_predictor，不带 -stage 后缀），
    对外为普通单实例；instance_role="stage" 标记下游从 svc 条目
    读取 stage 配置（model_path/port/device_ids/jsf_alias 等），
    role_anonymous=True 标记运行时目录/脚本名不带 -stage 后缀。

    Args:
        svc: 原始服务条目 dict
        comparison_cfg: comparison 配置块

    Returns:
        dict: 展开后的 stage 匿名实例条目
    """
    stage_cfg = comparison_cfg.get("stage") or {}
    if not isinstance(stage_cfg, dict):
        stage_cfg = {}
    instance = dict(svc)  # shallow copy
    instance["instance_role"] = "stage"
    instance["role_anonymous"] = True
    # port: comparison.stage.port > 原始 svc.port
    role_port = stage_cfg.get("port")
    if role_port:
        instance["port"] = int(role_port)
    # comparison.stage 字段透传到条目
    for key in COMPARISON_ROLE_FIELDS:
        if key in stage_cfg and stage_cfg[key] is not None:
            instance[key] = stage_cfg[key]
    # 匿名实例强制单实例
    instance["shard_count"] = 1
    instance["shard_index"] = 0
    instance["base_name"] = svc.get("name", "")
    return instance


def get_allinone_services(config, defaults=None):
    """解析 allinone 服务列表，过滤可选服务，展开分片。

    CTR allinone 部署在同一宿主机上以独立容器运行 9n_predictor、
    9n_proxy、9n_featureserver、9n_remoteps 等服务。单机部署时所有
    服务统一使用按 hardware_type 选择的镜像；多机部署时无设备主机
    （CPU 机器）上的服务使用 cpu_image_name。需分别配置端口和启动参数。

    optional=true 的服务（如 9n_remoteps）由 task YAML 通过 enable_key
    控制是否部署，缺省不部署。

    enabled_services 白名单（选择性部署）：
    - task YAML 声明 ``enabled_services: [9n_predictor]`` 时，只部署
      列表中的服务，其余跳过（含非 optional 服务）
    - 未声明时部署全部非可选服务（向后兼容）
    - 与 ``allinone_services`` 整体覆盖正交：白名单对最终服务列表生效

    分片展开（shard_count > 1）：
    - 每个分片生成独立的服务条目，name 为 ``{base_name}-{shard_index}``
    - 端口从 base_port 起递增：base_port + shard_index
    - startup_command 中的 ``{shard_index}`` / ``{shard_count}`` 占位符
      替换为实际值
    - 展开后各条目附带 shard_index / shard_count / base_name 字段

    对照展开（comparison.enabled=true）：
    - 9n_predictor 展开为 9n_predictor-base / 9n_predictor-stage 两个
      实例（base=生产最新 release，stage=开发态版本；predictor 不
      支持分片，始终单实例）
    - remoteps_mode=separate 时 9n_remoteps 同理展开，允许分片：
      分片命名 9n_remoteps-{role}-{idx}，端口按角色基准 + idx 递增
    - remoteps_mode=shared 时 9n_remoteps 不展开，走普通分片展开
      （remoteps 多分片构成一个参数服务，base/stage predictor 共享）
    - comparison.{role} 的 port/model_path/device_ids/jsf_alias/
      download_url 等字段透传到条目，下游按 instance_role 读取

    Args:
        config: 任务配置（task_config）
        defaults: ctr_config.json 默认值字典

    Returns:
        list[dict]: 启用的服务列表（分片/对照已展开，按 startup_order
        排序），每项含 name/image_name/port/startup_command/
        ready_endpoint/gpus/shm_size/optional/shard_index/shard_count/
        base_name/hw_type/startup_order；对照实例额外含 instance_role

    启动顺序（startup_order）：
    - 展开后的服务列表按 startup_order 稳定升序排序，缺省值 100
      （排在已知服务之后，同序保持配置相对顺序）
    - 默认依赖顺序：9n_remoteps(10) → 9n_predictor(20) →
      9n_featureserver(30) → 9n_proxy(40)
    - task YAML 可在 allinone_services 条目中覆盖 startup_order

    Raises:
        ValueError: 服务 name 或 port 重复
    """
    defaults = defaults if defaults is not None else _load_ctr_config_defaults()
    services = defaults.get("allinone_services") or []

    # task YAML 可通过 allinone_services 覆盖默认服务列表
    task_services = config.get("allinone_services")
    if task_services:
        services = task_services

    # enabled_services 白名单：task YAML 声明时只部署列表中的服务
    # （如 enabled_services: [9n_predictor]），未声明时部署全部非可选服务
    enabled_services = config.get("enabled_services")
    whitelist = set(str(s).strip() for s in enabled_services) if enabled_services else None

    enabled = []
    for svc in services:
        svc = dict(svc)  # shallow copy，避免修改默认配置
        name = svc.get("name", "")
        if whitelist is not None and name not in whitelist:
            logging.info(
                "CTR allinone: service %s skipped "
                "(not in enabled_services whitelist)",
                name,
            )
            continue
        if svc.get("optional"):
            enable_key = svc.get("enable_key") or f"enable_{name}"
            if not config.get(enable_key, False):
                logging.info(
                    "CTR allinone: optional service %s skipped "
                    "(%s not enabled in task config)",
                    name, enable_key,
                )
                continue
        enabled.append(svc)

    # 顶层 port 覆盖 predictor 服务条目端口（与 _build_script_params
    # 优先级一致：task YAML port > predictor 服务条目 port），确保
    # 容器端口映射、就绪探测、benchmark 目标地址与实际监听端口一致。
    top_port = config.get("port")
    if top_port:
        for svc in enabled:
            if svc.get("name") == "9n_predictor":
                svc["port"] = int(top_port)

    # 服务级端口覆盖：{base_name}_port（如 9n_predictor_port /
    # 9n_remoteps_port）优先级最高，允许按服务独立指定端口，避免
    # 同机部署或多服务场景下端口冲突（如顶层 port 覆盖 predictor 与
    # remoteps 默认基准端口同为 8010）。与 {base_name}_shard_count /
    # {base_name}_download_url 同模式，在分片展开前生效，分片按
    # 覆盖后的基准端口 + idx 递增。
    for svc in enabled:
        base_name = svc.get("name", "")
        svc_port_override = config.get(f"{base_name}_port")
        if svc_port_override:
            svc["port"] = int(svc_port_override)

    # 服务级主机覆盖：{base_name}_host（如 9n_remoteps_host），与
    # {base_name}_port 同模式，在对照展开前生效——separate 模式
    # comparison.{role}.host 覆盖角色实例 host；shared/匿名模式
    # remoteps 不展开，svc.host 保留为 9n_remoteps_host。下游 host
    # 解析优先读 svc.host，对照场景无需 deployment.instances 兜底。
    for svc in enabled:
        base_name = svc.get("name", "")
        svc_host_override = config.get(f"{base_name}_host")
        if svc_host_override:
            svc["host"] = str(svc_host_override).strip()

    # 对照展开：comparison.enabled=true 时，9n_predictor 展开为
    # 9n_predictor-base / 9n_predictor-stage 两个实例（base=生产最新
    # release，stage=开发态版本；predictor 不支持分片，始终单实例）；
    # remoteps_mode=separate 时 9n_remoteps 同理展开（允许分片，
    # force_single=False）。
    # comparison.{role} 的 port/model_path/device_ids/jsf_alias/
    # download_url 等字段透传到条目，下游函数按 instance_role 从条目读取。
    comparison_enabled, comparison_cfg = _get_comparison_config(config)
    comparison_remoteps_mode = (
        _resolve_comparison_remoteps_mode(comparison_cfg)
        if comparison_enabled else ""
    )
    if comparison_enabled:
        pre_expanded = []
        for svc in enabled:
            svc_base = svc.get("name", "")
            if svc_base == "9n_predictor":
                logging.info(
                    "CTR allinone: comparison enabled, expanding "
                    "9n_predictor into base/stage instances",
                )
                pre_expanded.extend(
                    _expand_comparison_instances(svc, comparison_cfg)
                )
            elif (svc_base == "9n_remoteps"
                  and comparison_remoteps_mode == "separate"):
                logging.info(
                    "CTR allinone: comparison separate mode, expanding "
                    "9n_remoteps into base/stage instances",
                )
                # 解析 remoteps 分片数（与分片展开循环同逻辑），
                # 作为角色端口递增步长——多分片时 base/stage 端口
                # 区间不重叠（base +0..N-1, stage +N..2N-1）
                rps_shard_base = (
                    svc.get("base_name", "") or svc.get("name", "")
                )
                rps_override = config.get(
                    f"{rps_shard_base}_shard_count"
                )
                if rps_override is not None:
                    rps_shard_count = int(rps_override)
                else:
                    rps_shard_count = int(
                        svc.get("shard_count", 1) or 1
                    )
                pre_expanded.extend(
                    _expand_comparison_instances(
                        svc, comparison_cfg, force_single=False,
                        port_increment=max(rps_shard_count, 1),
                    )
                )
            else:
                pre_expanded.append(svc)
        enabled = pre_expanded
    elif comparison_cfg.get("stage"):
        # 匿名模式：comparison.enabled=false 但配置了 comparison.stage，
        # 只展开 stage 单实例（实例名不带 -stage 后缀，对外普通单实例）。
        # remoteps 不展开（非 separate 模式），保持单实例。
        pre_expanded = []
        for svc in enabled:
            svc_base = svc.get("name", "")
            if svc_base == "9n_predictor":
                logging.info(
                    "CTR allinone: comparison disabled, deploying "
                    "stage-only anonymous instance (9n_predictor "
                    "without -stage suffix)",
                )
                pre_expanded.append(
                    _expand_anonymous_stage_instance(svc, comparison_cfg)
                )
            else:
                pre_expanded.append(svc)
        enabled = pre_expanded

    # 分片展开：shard_count > 1 的服务按分片数生成多个条目。
    # 支持 task YAML 便捷覆盖：{base_name}_shard_count > 服务条目 shard_count，
    # 与 {base_name}_download_url 同模式，无需重写整个 allinone_services 列表。
    #
    # 对照实例（instance_role 有值）：
    # - predictor 不支持分片（跳过分片展开，始终单实例）
    # - remoteps separate 模式允许分片展开（多分片构成一个参数服务，
    #   每角色各自 N 个分片），
    #   命名 {base_name}-{role}-{idx}（如 9n_remoteps-base-0），
    #   端口由 _expand_comparison_instances 按角色自动隔离：
    #   角色起点 = base_port + role_idx * shard_count，分片展开后
    #   在角色区间内 +idx 递增（如 shard_count=2 时 base 8110-8111 /
    #   stage 8112-8113，区间不重叠）；显式配置 comparison.{role}.port
    #   则作为该角色区间起点
    expanded = []
    for svc in enabled:
        instance_role = svc.get("instance_role", "")
        # 对照实例：仅 remoteps 支持分片展开（多分片构成一个参数服务），
        # predictor 不支持分片
        if instance_role and svc.get("base_name") != "9n_remoteps":
            svc.setdefault("shard_index", 0)
            svc.setdefault("shard_count", 1)
            expanded.append(svc)
            continue
        # 分片数 override key 基准：对照实例为原始 base_name
        # （9n_remoteps），非对照实例为服务名（base_name 未设置时回退 name）
        shard_base = svc.get("base_name", "") or svc.get("name", "")
        override_key = f"{shard_base}_shard_count"
        override_val = config.get(override_key)
        if override_val is not None:
            shard_count = int(override_val)
        else:
            shard_count = int(svc.get("shard_count", 1) or 1)
        # 分片命名基准：对照实例为 role 后缀名（9n_remoteps-base），
        # 非对照实例为服务名
        name_base = svc.get("name", "")
        base_port = int(svc.get("port", 9010))
        startup_tpl = svc.get("startup_command", "")

        if shard_count <= 1:
            svc.setdefault("shard_index", 0)
            svc.setdefault("shard_count", 1)
            svc.setdefault("base_name", shard_base)
            expanded.append(svc)
            continue

        logging.info(
            "CTR allinone: expanding service %s into %d shards "
            "(ports %d-%d)",
            name_base, shard_count, base_port, base_port + shard_count - 1,
        )
        for idx in range(shard_count):
            shard = dict(svc)
            shard["name"] = f"{name_base}-{idx}"
            shard["port"] = base_port + idx
            shard["shard_index"] = idx
            shard["shard_count"] = shard_count
            shard["base_name"] = shard_base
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

    # 启动顺序排序：按 startup_order 稳定升序排列（缺省 100，排在已知
    # 服务之后；同序保持配置相对顺序）。确保依赖顺序：remoteps(10) →
    # predictor(20) → featureserver(30) → proxy(40)，分片展开后同
    # base_name 的分片相邻。容器创建与服务启动均遵循此顺序。
    expanded.sort(key=lambda s: int(s.get("startup_order", 100)))

    # 校验 name 唯一性（展开后）
    names = [s.get("name", "") for s in expanded]
    if len(names) != len(set(names)):
        raise ValueError(
            f"Duplicate service names in allinone_services: {names}"
        )

    # 端口唯一性：多机部署按主机分组校验（不同主机端口可重叠），
    # 单机部署统一校验。主机取值优先 svc.host（comparison.{role}.host
    # / {base_name}_host 透传），回退 service_hosts 映射，均无则 local。
    service_hosts = resolve_ctr_service_hosts(config)
    multi_host = bool(service_hosts) or any(
        str(s.get("host", "") or "").strip() for s in expanded
    )
    if multi_host:
        host_ports = {}
        for s in expanded:
            svc_host = str(s.get("host", "") or "").strip()
            if svc_host:
                host = svc_host
            else:
                base = s.get("base_name", s.get("name", ""))
                host_value = service_hosts.get(base, "")
                host = host_value.split(",")[0] if host_value else "local"
            port = s.get("port")
            if port in host_ports.setdefault(host, []):
                raise ValueError(
                    f"Duplicate port {port} on host {host} "
                    f"in allinone_services"
                )
            host_ports[host].append(port)
    else:
        ports = [s.get("port") for s in expanded]
        if len(ports) != len(set(ports)):
            raise ValueError(
                f"Duplicate service ports in allinone_services: {ports}"
            )

    # 镜像选择：
    # - 仅 9n_predictor 按任务 hardware_type 从顶层 gpu_image_name /
    #   cpu_image_name / npu_image_name 选择镜像——predictor 是唯一依赖
    #   NPU/GPU 运行时的服务。
    # - 其余服务（9n_proxy / 9n_featureserver / 9n_remoteps）始终使用
    #   cpu_image_name，避免在 CPU 机器上拉取大型 NPU/GPU 镜像。
    # - 多机部署：predictor 所在主机无 device_ids 时降级为 CPU 镜像。
    #   device_ids 来源：svc 条目（comparison.{role}.device_ids 透传）
    #   或 deployment.instances role 映射，任一有值即视为有设备。
    # 服务级 image_name 非空时优先使用（向后兼容显式覆盖）。
    svc_with_devices = set()
    if multi_host:
        _deployment = config.get("deployment") or {}
        for _inst in (_deployment.get("instances") or []):
            if not isinstance(_inst, dict) or not _inst.get("device_ids"):
                continue
            _role = str(_inst.get("role", "")).strip().lower()
            _base = CTR_INSTANCE_ROLE_MAP.get(_role, "")
            if not _base and _role in CTR_SERVICE_HOME_KEYS:
                _base = _role
            if _base:
                svc_with_devices.add(_base)

    _task_hw_type = resolve_hardware_type(config, defaults)
    for svc in expanded:
        _base = svc.get("base_name", svc.get("name", ""))
        _is_predictor = (_base == "9n_predictor")
        if _is_predictor:
            # predictor：多机部署时所在主机无 device_ids 则降级 CPU。
            # svc 条目 device_ids 来自 comparison.{role}.device_ids 透传，
            # int 0 / str "0" / [0] 均表示分配了设备；仅 None/[]/"" 为无设备。
            _dev = svc.get("device_ids")
            if _dev is None:
                _svc_has_devices = False
            elif isinstance(_dev, (list, tuple)):
                _svc_has_devices = len(_dev) > 0
            else:
                _svc_has_devices = str(_dev).strip() != ""
            _has_devices = (_base in svc_with_devices) or _svc_has_devices
            _on_cpu_host = multi_host and not _has_devices
            svc["hw_type"] = "cpu" if _on_cpu_host else _task_hw_type
        else:
            # 非 predictor 服务不依赖 NPU/GPU 运行时，始终 CPU
            svc["hw_type"] = "cpu"
        # 标记服务级硬件类型，供容器创建决定是否挂载 NPU 设备/卷
        if not svc.get("image_name"):
            if svc["hw_type"] == "cpu":
                _cpu_image = defaults.get("cpu_image_name") or ""
                if _cpu_image:
                    svc["image_name"] = _cpu_image
                    logging.info(
                        "CTR allinone: service %s uses cpu_image_name %s "
                        "(non-predictor or CPU host)",
                        svc.get("name"), _cpu_image,
                    )
                    continue
            svc["image_name"] = resolve_ctr_image_name(config, defaults)

    return expanded


def get_ctr_benchmark_endpoint(config, defaults=None):
    """根据 benchmark_target_service 返回 benchmark 请求目标 (host, port)。

    CTR allinone 部署支持将 benchmark 请求发到 9n_proxy（经代理转发）
    或直连 9n_predictor，由 benchmark_target_service 配置控制。

    多机部署时，目标服务可能在远端主机上——通过 resolve_ctr_service_hosts
    的服务-主机映射（comparison.{role}.host / {base_name}_host /
    deployment.instances）解析目标主机地址；匹配到具体服务条目时优先
    svc.host（对照 base/stage 异机时各自正确）；单机部署回退
    host_addr/127.0.0.1。

    若目标服务被分片展开（name 变为 ``{base}-{idx}``），回退到首个
    分片 ``{target}-0`` 的端口。

    若目标服务被对照展开（comparison.enabled=true 时 9n_predictor 变为
    ``{base}-base`` / ``{base}-stage``），回退到首个对照实例（base，
    与 resolve_ctr_service_hosts 取逗号列表首个一致）；显式指定
    ``9n_predictor-stage`` 等带角色后缀的名字时精确匹配各自实例。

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

    # 多机部署：目标服务的主机地址
    service_hosts = resolve_ctr_service_hosts(config)
    # target 可能是分片名（9n_predictor-0），取 base_name 查映射
    target_base = target.rsplit("-", 1)[0] if "-" in target else target
    remote_host = ""
    for base_key in (target, target_base):
        host_value = service_hosts.get(base_key, "")
        if host_value:
            remote_host = host_value.split(",")[0]
            break

    if remote_host:
        host = remote_host
    else:
        host = config.get("host_addr", "127.0.0.1")
        if host in ("0.0.0.0", None, ""):
            host = "127.0.0.1"

    services = get_allinone_services(config, defaults)

    # 1. 精确匹配服务名（svc.host 优先：对照 base/stage 异机时各自正确）
    for svc in services:
        if svc.get("name") == target:
            svc_host = str(svc.get("host", "") or "").strip()
            return (svc_host or host), int(svc.get("port", 9010))

    # 2. 分片服务回退：目标被展开为 {target}-{idx}，取首个分片
    first_shard_name = f"{target}-0"
    for svc in services:
        if svc.get("name") == first_shard_name:
            logging.warning(
                "benchmark_target_service %r is sharded, "
                "using first shard %s (port %s)",
                target, first_shard_name, svc.get("port"),
            )
            svc_host = str(svc.get("host", "") or "").strip()
            return (svc_host or host), int(svc.get("port", 9010))

    # 2.5 对照实例回退：目标被对照展开为 {target}-base / {target}-stage
    # （comparison.enabled=true 时 9n_predictor 展开为 -base/-stage），
    # 取首个实例（base——COMPARISON_ROLES 展开顺序保证 base 在前，与
    # resolve_ctr_service_hosts 取逗号列表首个一致）。instance_role
    # 标记区分对照实例与分片（分片无 instance_role，已在 step 2 命中）。
    for svc in services:
        if svc.get("base_name") == target and svc.get("instance_role"):
            logging.warning(
                "benchmark_target_service %r is comparison-expanded, "
                "using first instance %s (port %s)",
                target, svc.get("name"), svc.get("port"),
            )
            svc_host = str(svc.get("host", "") or "").strip()
            return (svc_host or host), int(svc.get("port", 9010))

    # 3. 回退到 9n_predictor（对照展开时回退到 9n_predictor-base）
    logging.warning(
        "benchmark_target_service %r not in enabled services, "
        "falling back to 9n_predictor", target,
    )
    for svc in services:
        if svc.get("name") == "9n_predictor" or (
            svc.get("base_name") == "9n_predictor"
            and svc.get("instance_role")
        ):
            svc_host = str(svc.get("host", "") or "").strip()
            return (svc_host or host), int(svc.get("port", 9010))

    # 兜底：9n_predictor_port > task YAML port > 9010，与 _build_script_params 一致
    return host, int(
        config.get("9n_predictor_port")
        or config.get("port", 9010)
        or 9010
    )


# 各服务的二进制相对路径（相对于 service_home）
# 发布包解压后为扁平结构：bin/ + conf/ + lib/ 在 service_home 下
CTR_SERVICE_BINARY_PATHS = {
    "9n_predictor": "bin/9n_predictor_server",
    "9n_proxy": "bin/9n_proxy_server",
    "9n_featureserver": "bin/onefs",
    "9n_remoteps": "bin/9n_predictor_ps",
}

# 各服务的 home 目录配置键（ctr_config.json / task YAML 中）
CTR_SERVICE_HOME_KEYS = {
    "9n_predictor": "ctr_home",
    "9n_proxy": "proxy_home",
    "9n_featureserver": "featureserver_home",
    "9n_remoteps": "remoteps_home",
}

# 各服务在 outputs 目录下的默认子目录名（发布包解压目录 = 运行时目录）。
# home 配置键值为空时，发布包解压到 {output_dir}/{default_dir} 下，
# 避免解压到 /workspace 顶层污染 xTask 工作目录。
#
# 命名约定：home 目录与模板 RUNTIME_DIR 同名（统一下划线），
# 发布包解压目录即运行时目录，启动脚本 cd 进入后 conf/logs 在其下生成。
# 模板启动时 rm -rf ./conf 清理的是解压包自带 conf，随后脚本重新生成全部
# conf 文件（heredoc），不影响运行。
# predictor:     home=runtime=./9n_predictor
# proxy:         home=runtime=./9n_proxy
# featureserver: home=runtime=./9n_featureserver
# remoteps:      home=./9n_remoteps, runtime=./9n_remoteps-{SHARD_INDEX}
#                （非对照分片隔离），对照实例 runtime=./9n_remoteps-{role}[-{idx}]
#                （role+分片隔离，见 _build_service_script_params RUNTIME_DIR_NAME）
CTR_SERVICE_DEFAULT_DIRS = {
    "9n_predictor": "9n_predictor",
    "9n_proxy": "9n_proxy",
    "9n_featureserver": "9n_featureserver",
    "9n_remoteps": "9n_remoteps",
}

# deployment.instances 中 role 到 CTR 服务 base_name 的映射。
# 用户在 YAML 中写 role: predictor / proxy / featureserver / remoteps，
# 映射到 allinone_services 中的 9n_predictor / 9n_proxy 等服务名。
CTR_INSTANCE_ROLE_MAP = {
    "predictor": "9n_predictor",
    "proxy": "9n_proxy",
    "featureserver": "9n_featureserver",
    "remoteps": "9n_remoteps",
}


def resolve_ctr_service_hosts(task_config):
    """从部署配置解析 CTR 服务到主机的映射。

    CTR 多机部署通过以下来源指定服务运行的主机（优先级从高到低，
    高优先级来源覆盖低优先级对同一服务的映射）：

    1. ``comparison.{role}.host``：对照部署角色主机——9n_predictor
       必然从角色读取（base/stage 可异机，累积为逗号分隔列表）；
       remoteps_mode=separate 时 9n_remoteps 同理从角色读取
    2. ``{base_name}_host`` 顶层便捷覆盖（如 ``9n_remoteps_host``）：
       补充角色映射未覆盖的服务（shared/匿名模式 remoteps 主机）
    3. ``deployment.instances`` 角色映射（向后兼容非对照多机部署）：
    ::

        deployment:
          instances:
            - host: 10.0.0.1
              role: predictor
              device_ids: [0, 1]
            - host: 10.0.0.2
              role: remoteps

    role 值（predictor/proxy/featureserver/remoteps）通过
    CTR_INSTANCE_ROLE_MAP 映射到 allinone_services 中的服务 base_name。

    同一主机可承载多个服务（多条 instance 同 host 不同 role）；
    同一服务也可多实例（多条 instance 同 role 不同 host，或对照
    base/stage 异机），此时映射值为逗号分隔的多主机列表。

    Args:
        task_config: 任务配置（task_config）

    Returns:
        dict: {service_base_name: host}；无任何主机配置时返回空 dict。
        多实例服务值为 "host1,host2" 逗号分隔。
    """
    deployment = task_config.get("deployment") or {}
    instances = deployment.get("instances") or []
    result = {}
    for inst in instances:
        if not isinstance(inst, dict):
            continue
        role = str(inst.get("role", "")).strip().lower()
        base_name = CTR_INSTANCE_ROLE_MAP.get(role, "")
        if not base_name:
            # 允许直接写 9n_predictor 等完整服务名作为 role
            base_name = role if role in CTR_SERVICE_HOME_KEYS else ""
        if not base_name:
            continue
        host = str(inst.get("host", "")).strip()
        if not host:
            continue
        if base_name in result:
            # 同一服务多实例（分布式分片）：累积主机列表
            existing = result[base_name]
            if host not in existing.split(","):
                result[base_name] = f"{existing},{host}"
        else:
            result[base_name] = host

    # {base_name}_host 顶层便捷覆盖（如 9n_remoteps_host）：
    # 补充 deployment.instances 未覆盖的服务主机。对照 shared/匿名
    # 模式下 remoteps 不展开、无 svc.host，从此处读取部署主机。
    for base_name in CTR_SERVICE_HOME_KEYS:
        host = str(task_config.get(f"{base_name}_host", "") or "").strip()
        if not host:
            continue
        if base_name in result:
            if host not in result[base_name].split(","):
                result[base_name] = f"{result[base_name]},{host}"
        else:
            result[base_name] = host

    # comparison.{role}.host：对照部署角色主机，优先级最高（覆盖
    # deployment.instances / {base_name}_host 对同一服务的映射）。
    # 9n_predictor 必然从角色读取；remoteps_mode=separate 时
    # 9n_remoteps 也从角色读取（与 svc 条目透传逻辑一致）。
    # enabled=false 匿名模式同样生效（comparison.stage.host）。
    _comp_enabled, comp_cfg = _get_comparison_config(task_config)
    if comp_cfg:
        comp_remoteps_mode = _resolve_comparison_remoteps_mode(comp_cfg)
        role_hosts = []
        for role in COMPARISON_ROLES:
            role_cfg = comp_cfg.get(role) or {}
            if not isinstance(role_cfg, dict):
                continue
            host = str(role_cfg.get("host", "") or "").strip()
            if host and host not in role_hosts:
                role_hosts.append(host)
        if role_hosts:
            result["9n_predictor"] = ",".join(role_hosts)
            if comp_remoteps_mode == "separate":
                result["9n_remoteps"] = ",".join(role_hosts)

    return result


def get_ctr_service_host(task_config, svc, defaults=None):
    """解析单个服务运行的主机地址。

    Args:
        task_config: 任务配置
        svc: 服务条目 dict（含 base_name）
        defaults: ctr_config.json 默认值（未使用，保持接口一致）

    Returns:
        str: 主机地址；单机部署（无 deployment.instances）返回空字符串
        表示本地。多实例服务返回首个主机。
    """
    base_name = svc.get("base_name", svc.get("name", ""))
    hosts = resolve_ctr_service_hosts(task_config)
    host_value = hosts.get(base_name, "")
    # 多实例取首个（启动命令按服务名展开，分片由 shard_count 处理）
    return host_value.split(",")[0] if host_value else ""


def is_ctr_multi_host(task_config):
    """判断 CTR 是否为多机部署（服务分布在不同主机上）。

    主机来源经 resolve_ctr_service_hosts 解析：comparison.{role}.host /
    {base_name}_host / deployment.instances。

    Returns:
        bool: 解析出的不同主机数 >= 2 时为 True。
    """
    hosts = resolve_ctr_service_hosts(task_config)
    unique_hosts = set()
    for value in hosts.values():
        unique_hosts.update(value.split(","))
    return len(unique_hosts) > 1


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


def _resolve_service_home(config, svc, defaults, output_file_path):
    """解析服务 home 目录，空值时自动定位到 outputs 目录下。

    解析优先级：
    1. task YAML 顶层显式配置（ctr_home / proxy_home 等）非空 → 直接使用（显式覆盖，向后兼容）
    2. allinone_services 条目的 home 字段非空 → 直接使用（与 download_url 同级配置）
    3. ctr_config.json 顶层默认值非空 → 直接使用（向后兼容）
    4. 均为空 → {容器映射后的 output_dir}/{CTR_SERVICE_DEFAULT_DIRS[base_name]}

    home 与 download_url 同为服务条目属性（从哪下载 → 解压到哪），
    配置在 allinone_services 条目内；顶层 key 保留向后兼容，且优先级更高
    （task YAML 顶层显式配置 > 服务条目 home > defaults 顶层 > 自动解析）。

    Args:
        config: 任务配置（task_config）
        svc: 服务条目 dict（含 name/base_name/home 等）
        defaults: ctr_config.json 默认值字典
        output_file_path: 任务输出目录（宿主机路径）

    Returns:
        str: 服务 home 目录路径（容器内路径）
    """
    base_name = svc.get("base_name", svc.get("name", ""))
    home_key = CTR_SERVICE_HOME_KEYS.get(base_name, f"{base_name}_home")
    # 优先级 1：task YAML 顶层显式配置（显式覆盖，向后兼容）
    explicit = str(config.get(home_key, "") or "").strip()
    if explicit:
        return explicit
    # 优先级 2：服务条目 home 字段（allinone_services 内，与 download_url 同级）
    svc_home = str(svc.get("home", "") or "").strip()
    if svc_home:
        return svc_home
    # 优先级 3：ctr_config.json 顶层默认值（向后兼容）
    default_home = str(defaults.get(home_key, "") or "").strip()
    if default_home:
        return default_home
    # 优先级 4：自动定位到 outputs 目录下
    default_dir = CTR_SERVICE_DEFAULT_DIRS.get(base_name, base_name)
    if not output_file_path:
        # 无输出目录时回退 /workspace/{dir}（不应发生，防御性处理）
        return f"/workspace/{default_dir}"
    from xtask.utils.container_manager import path_mapping_in_container

    container_output = path_mapping_in_container(str(output_file_path))
    return f"{container_output}/{default_dir}"


def _get_service_home(config, svc, defaults=None, output_file_path=None):
    """解析服务的 home 目录路径。

    Args:
        config: 任务配置（task_config）
        svc: 服务条目 dict
        defaults: ctr_config.json 默认值字典
        output_file_path: 任务输出目录（宿主机路径），用于自动解析

    Returns:
        str: 服务 home 目录绝对路径（容器内）
    """
    if defaults is None:
        defaults = _load_ctr_config_defaults()
    return _resolve_service_home(
        config, svc, defaults, output_file_path
    )


# 容器内 workspace 挂载点（ContainerConfig.working_dir）
_CTR_CONTAINER_WORKSPACE = "/workspace"


def _is_remote_download_url(url):
    """判断 download_url 是否为远程 URL（http/https/ftp）。

    非远程 URL 视为本地路径（如 ./pkg.tgz 或 /data/pkg.tgz），
    在容器内通过 cp 复制而非 wget 下载。
    """
    stripped = str(url or "").strip()
    return stripped.startswith(("http://", "https://", "ftp://"))


def _resolve_local_download_path(download_url):
    """将本地 download_url 解析为容器内绝对路径。

    容器 working_dir 为 /workspace，宿主机 workspace 通过 volume
    挂载到容器 /workspace，因此：
      - 相对路径（./pkg.tgz 或 pkg.tgz）→ /workspace/pkg.tgz
      - 绝对路径（/data/pkg.tgz）→ 原样返回（假定已是容器内路径）
    """
    path = str(download_url or "").strip()
    if path.startswith("/"):
        return path
    # 去掉 ./ 前缀后拼接到 /workspace
    while path.startswith("./"):
        path = path[2:]
    return f"{_CTR_CONTAINER_WORKSPACE}/{path}"


def generate_ctr_download_command(
    config, svc, defaults=None, output_file_path=None
):
    """生成 CTR 服务发布包下载+解压命令。

    下载 .tgz 发布包到服务 home 目录并解压，替代镜像预置二进制。
    幂等设计：二进制已存在时跳过下载。

    发布包结构约定：解压后在 service_home 下生成 bin/、conf/、lib/ 等
    目录（扁平结构），二进制位于 {service_home}/{binary_rel_path}。

    Args:
        config: 任务配置（task_config）
        svc: 服务条目 dict（含 name/base_name 等）
        defaults: ctr_config.json 默认值字典
        output_file_path: 任务输出目录（宿主机路径），home 为空时
            发布包自动解压到 {output_dir}/{service_dir} 下

    Returns:
        str: 下载命令字符串；download_url 为空时返回空字符串
    """
    if defaults is None:
        defaults = _load_ctr_config_defaults()

    download_url = _get_service_download_url(config, svc, defaults)
    if not download_url:
        return ""

    base_name = svc.get("base_name", svc.get("name", ""))
    service_home = _get_service_home(
        config, svc, defaults, output_file_path=output_file_path
    )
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

    # 获取方式：远程 URL 用 wget，本地路径用 cp（容器内 /workspace 下）
    if _is_remote_download_url(download_url):
        fetch_cmd = f"{proxy_env}wget --no-verbose -O {tgz_path} '{download_url}'"
    else:
        local_path = _resolve_local_download_path(download_url)
        fetch_cmd = (
            f"if [ ! -f '{local_path}' ]; then "
            f"echo 'ERROR: local release package not found at {local_path}'; "
            f"exit 1; "
            f"fi && "
            f"cp '{local_path}' {tgz_path}"
        )

    # 幂等：二进制已存在则跳过（仍补 chmod +x，处理镜像预置或历史解压
    # 无执行权限的二进制）；否则获取+解压+扁平化+校验+赋执行权限。
    # tar 解压保留归档权限位，发布包内二进制可能无 +x，启动时会
    # Permission denied，故统一在下载阶段强制赋可执行权限。
    return (
        f"if [ -f '{binary_path}' ]; then "
        f"echo 'Binary already exists at {binary_path}, skipping download.'; "
        f"chmod +x '{binary_path}'; "
        f"else "
        f"mkdir -p {service_home} && "
        f"{fetch_cmd} && "
        f"cd {service_home} && "
        f"tar xzf {tgz_path} && "
        f"rm -f {tgz_path} && "
        f"{flatten_cmd} && "
        f"{verify_cmd} && "
        f"chmod +x '{binary_path}' && "
        f"echo 'Downloaded and extracted {download_url} to {service_home}'; "
        f"fi"
    )


def _get_service_lib_download_url(config, svc, defaults=None):
    """解析服务 lib 依赖包下载 URL（如 featureserver 的 libfg）。

    优先级：task YAML 的 {base_name}_lib_download_url > 服务条目
    lib_download_url，与 _get_service_download_url 同模式。

    Args:
        config: 任务配置（task_config）
        svc: 服务条目 dict
        defaults: ctr_config.json 默认值字典（保留接口对称，当前未使用）

    Returns:
        str: lib 下载 URL，空字符串表示无 lib 依赖需下载
    """
    base_name = svc.get("base_name", svc.get("name", ""))

    # task YAML 便捷覆盖：{base_name}_lib_download_url
    override_key = f"{base_name}_lib_download_url"
    override_url = config.get(override_key)
    if override_url is not None:
        return str(override_url).strip()

    # 服务条目中的 lib_download_url（ctr_config.json 或 task YAML）
    return str(svc.get("lib_download_url", "") or "").strip()


def generate_ctr_lib_download_command(
    config, svc, defaults=None, output_file_path=None
):
    """生成 CTR 服务 lib 依赖包下载+解压命令（如 featureserver 的 libfg）。

    主发布包（download_url）有时不含全部动态库依赖（如 featureserver
    的 libfg.so 需独立获取）。本命令下载 lib .tgz 包，解压后将包内所有
    .so 文件复制到 {service_home}/lib/，供启动脚本通过
    LD_LIBRARY_PATH 和 --onefg_dynamic_lib_path 加载。

    幂等设计：{service_home}/lib/libfg.so 已存在时跳过下载。

    Args:
        config: 任务配置（task_config）
        svc: 服务条目 dict（含 name/base_name/lib_download_url 等）
        defaults: ctr_config.json 默认值字典
        output_file_path: 任务输出目录（宿主机路径），home 为空时
            lib 解压到 {output_dir}/{service_dir}/lib 下

    Returns:
        str: lib 下载命令字符串；lib_download_url 为空时返回空字符串
    """
    if defaults is None:
        defaults = _load_ctr_config_defaults()

    lib_url = _get_service_lib_download_url(config, svc, defaults)
    if not lib_url:
        return ""

    base_name = svc.get("base_name", svc.get("name", ""))
    service_home = _get_service_home(
        config, svc, defaults, output_file_path=output_file_path
    )
    lib_dir = f"{service_home}/lib"
    libfg_path = f"{lib_dir}/libfg.so"

    # 代理设置（与主发布包下载一致：内网 OSS 可能需要代理）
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

    lib_tgz = f"/tmp/{base_name}_lib.tgz"
    lib_extract = f"/tmp/{base_name}_lib_extract"

    # 获取方式：远程 URL 用 wget，本地路径用 cp（容器内 /workspace 下）
    if _is_remote_download_url(lib_url):
        fetch_cmd = f"{proxy_env}wget --no-verbose -O {lib_tgz} '{lib_url}'"
    else:
        local_path = _resolve_local_download_path(lib_url)
        fetch_cmd = (
            f"if [ ! -f '{local_path}' ]; then "
            f"echo 'ERROR: local lib package not found at {local_path}'; "
            f"exit 1; "
            f"fi && "
            f"cp '{local_path}' {lib_tgz}"
        )

    # 定位并复制动态库：libfg 包内部结构未知（可能扁平或含嵌套目录），
    # 用 find 在解压目录中按 *.so / *.so.* 定位全部动态库并复制到 lib/。
    # 同时匹配符号链接（-type l）——libssl.so.10 等依赖通常是指向
    # libssl.so.1.0.2k 的符号链接，仅 -type f 会漏掉链接名导致 dlopen
    # 找不到依赖库；cp -fL 解引用链接生成真实文件。
    # find 未命中时返回 0（非错误），由后续 verify_cmd 校验兜底。
    #
    # 重要：本命令通过 exec_in_container 的 sh -c "<cmd>" 执行
    # （shell=True），因此：
    #   1. 不能使用双引号——会破坏外层 sh -c "..." 的引号配对
    #   2. find 分组的 \( \) 和 -exec 终结符 \; 必须写成 \\\\( \\\\)
    #      和 \\\\;——外层 double-quote 中 \\\\ 转义为 \\，宿主 shell
    #      再将 \\ 转义为 \，容器内 find 收到 \( \) 和 \;
    #   3. find -exec 的 {} 写成 {{}}（f-string 转义）
    relocate_cmd = (
        f"find {lib_extract} \\\\( -type f -o -type l \\\\) \\\\( -name '*.so' -o -name '*.so.*' \\\\) "
        f"-exec cp -fL {{}} {lib_dir}/ \\\\; 2>/dev/null || true"
    )

    # 校验：libfg.so 不在预期路径则报错（列出 lib/ 实际内容辅助排查），
    # 避免延迟到启动脚本才失败。
    verify_cmd = (
        f"if [ ! -f '{libfg_path}' ]; then "
        f"echo 'ERROR: libfg.so not found at {libfg_path} "
        f"after lib package extraction'; "
        f"find {lib_dir} -maxdepth 3 2>/dev/null | head -30; "
        f"exit 1; "
        f"fi"
    )

    # 幂等：libfg.so 已存在则跳过；否则获取+解压+复制+校验+清理
    return (
        f"if [ -f '{libfg_path}' ]; then "
        f"echo 'libfg.so already exists at {libfg_path}, "
        f"skipping lib download.'; "
        f"else "
        f"mkdir -p {lib_dir} && "
        f"{fetch_cmd} && "
        f"rm -rf {lib_extract} && mkdir -p {lib_extract} && "
        f"tar xzf {lib_tgz} -C {lib_extract} && "
        f"rm -f {lib_tgz} && "
        f"{relocate_cmd} && "
        f"rm -rf {lib_extract} && "
        f"{verify_cmd} && "
        f"echo 'Downloaded and extracted {lib_url} to {lib_dir}'; "
        f"fi"
    )


# 9n_predictor_extensiable_param 分组支持的目标配置文件名。
# YAML 中以这些名称为 key 的子字典会路由到对应配置文件，
# 其余扁平键值对默认归入 gflags（向后兼容）。
EXT_PARAM_TARGETS = ("gflags", "dict_conf")


def _split_extensiable_param(extensiable_param):
    """将扩展参数按目标配置文件分组。

    支持两种 YAML 配置形式：
    1. 扁平键值对（向后兼容）：全部归入 gflags 组
       9n_predictor_extensiable_param:
         thread_num: 8
    2. 按配置文件分组：以 EXT_PARAM_TARGETS 中的名称为 key 的
       子字典归入对应组，可与扁平键混用
       9n_predictor_extensiable_param:
         gflags:
           thread_num: 8
         dict_conf:
           ps_jsf_prefix: pred-gp-g36281m115486-ht

    Returns:
        dict[str, dict]: {目标名: {key: value}}，如
            {"gflags": {"thread_num": 8},
             "dict_conf": {"ps_jsf_prefix": "xxx"}}
    """
    grouped = {}
    for key, value in (extensiable_param or {}).items():
        if key in EXT_PARAM_TARGETS and isinstance(value, dict):
            grouped.setdefault(key, {}).update(value)
        else:
            grouped.setdefault("gflags", {})[key] = value
    return grouped


def _render_dict_conf_ext(dict_conf_fields):
    """渲染 dict.conf 扩展字段为 JSON 片段。

    dict.conf 由模板 heredoc 生成（JSON 数组），扩展字段渲染为
    模型对象内的追加字段，插入到 "update_interval" 之后：
        "update_interval": -1,
        "ps_jsf_prefix": "xxx"

    值类型由 json.dumps 处理：str 加引号，int/float/bool/None
    按 JSON 原生类型输出。

    Returns:
        str: ',\\n    "k1": v1,...' 片段；无字段时为空串
        （dict.conf 保持基础三字段结构）。
    """
    if not dict_conf_fields:
        return ""
    parts = [
        '    "%s": %s' % (k, json.dumps(v))
        for k, v in dict_conf_fields.items()
    ]
    return ",\n" + ",\n".join(parts)


def _ensure_test_suffix(prefix):
    """确保 ps_jsf_prefix 带 test 标识，不与生产 JSF 别名冲突。

    remoteps 向 JSF 注册中心（i.jsf.jd.com）注册 {ps_jsf_prefix}-{i}-{n}
    别名，prefix 与生产一致将抢占生产别名（生产流量打到测试机器）。
    约定：值已含 -test/_test 片段视为测试标识原样返回，否则追加 -test。
    """
    if not prefix:
        return prefix
    if "-test" in prefix or "_test" in prefix:
        return prefix
    return prefix + "-test"


def _is_remoteps_deployed(config, defaults=None):
    """判断任务是否部署 9n_remoteps（决定 ps_jsf_prefix 是否强制 test 标识）。

    复用 get_allinone_services 的过滤规则（enabled_services 白名单 +
    optional enable_key），但不做镜像解析/分片展开/端口校验——
    仅判断 9n_remoteps 是否在启用列表中，避免对精简 defaults
    （如单测 mock 无镜像配置）产生镜像解析副作用。
    """
    if defaults is None:
        defaults = _load_ctr_config_defaults()
    services = (
        config.get("allinone_services")
        or defaults.get("allinone_services")
        or []
    )
    enabled_services = config.get("enabled_services")
    whitelist = (
        set(str(s).strip() for s in enabled_services)
        if enabled_services else None
    )
    for svc in services:
        name = svc.get("name", "")
        if whitelist is not None and name not in whitelist:
            continue
        if svc.get("optional"):
            enable_key = svc.get("enable_key") or f"enable_{name}"
            if not config.get(enable_key, False):
                continue
        if name == "9n_remoteps":
            return True
    return False


def _resolve_ps_jsf_prefix(config, defaults=None, force_test=None):
    """解析 ps_jsf_prefix（remoteps JSF 别名前缀）。

    remoteps 定义自己的别名，predictor dict.conf 从同一来源获取
    （predictor 按 {ps_jsf_prefix}-{i}-{n} 发现 remoteps）。
    优先级：
      1. 9n_remoteps_extensiable_param.dict_conf.ps_jsf_prefix（分组形式）
      2. 9n_remoteps_extensiable_param.ps_jsf_prefix（扁平形式）
      3. 9n_predictor_extensiable_param.dict_conf.ps_jsf_prefix（向后兼容）
      4. 9n_predictor_extensiable_param.ps_jsf_prefix（扁平形式）
      5. 默认 xtask-ctr-test（防呆，不与生产别名冲突）

    test 标识强制（防生产别名冲突）：
      remoteps 部署时（向 JSF 注册中心注册别名），解析值不含 test 标识
      则自动追加 -test（_ensure_test_suffix），避免抢占生产别名；
      localps 模式（连生产 PS，仅消费不注册）不强制，保留生产别名。
      force_test 显式覆盖自动判断（remoteps 脚本生成传 True）。
    """
    remoteps_ext = config.get("9n_remoteps_extensiable_param", {}) or {}
    remoteps_dict_conf = remoteps_ext.get("dict_conf", {}) or {}
    predictor_ext = config.get("9n_predictor_extensiable_param", {}) or {}
    predictor_dict_conf = predictor_ext.get("dict_conf", {}) or {}
    prefix = (
        remoteps_dict_conf.get("ps_jsf_prefix", "")
        or remoteps_ext.get("ps_jsf_prefix", "")
        or predictor_dict_conf.get("ps_jsf_prefix", "")
        or predictor_ext.get("ps_jsf_prefix", "")
        or "xtask-ctr-test"
    )
    if force_test is None:
        force_test = _is_remoteps_deployed(config, defaults)
    if force_test:
        prefix = _ensure_test_suffix(prefix)
    return prefix


def _build_script_params(config, output_file_path=None, svc=None):
    """构建模板替换参数。

    Args:
        config: 任务配置（task_config）
        output_file_path: 任务输出目录（宿主机路径）
        svc: 服务条目 dict（对照展开后的实例）；None 时向后兼容，
            从 config 顶层读取。对照实例（instance_role 非空）时，
            model_path/port/device_ids/jsf_alias/model_id 从 svc 条目
            读取（get_allinone_services 对照展开时从 comparison.{role}
            透传），实现 base/stage 各自独立配置。
    """
    defaults = _load_ctr_config_defaults()

    hardware_type = resolve_hardware_type(config, defaults)

    # 对照部署：按 instance_role 从 svc 条目读取覆盖值
    instance_role = (svc or {}).get("instance_role", "")

    model_path = config.get("model_path", "")
    if instance_role and svc.get("model_path"):
        model_path = svc["model_path"]

    served_model_name = config.get("served_model_name", "")
    if instance_role and svc.get("model_id"):
        served_model_name = svc["model_id"]

    device_ids = config.get("device_ids") or [0]
    if instance_role and svc.get("device_ids") is not None:
        device_ids = svc["device_ids"]
    if isinstance(device_ids, int):
        device_ids = [device_ids]
    elif isinstance(device_ids, str):
        device_ids = [int(d) for d in device_ids.split(",") if d.strip()]
    visible_devices = ",".join(str(d) for d in device_ids)

    # predictor 服务条目：home/predictor_bins_path/port 均从条目内读取，
    # task YAML 顶层同名 key 保留向后兼容（优先级更高）。
    raw_services = (
        config.get("allinone_services")
        or defaults.get("allinone_services")
        or []
    )
    predictor_svc = next(
        (s for s in raw_services if s.get("name") == "9n_predictor"),
        {"name": "9n_predictor"},
    )

    # port: 9n_predictor_port > task YAML port > predictor 服务条目 port > 9010
    # 9n_predictor_port 优先级最高，与 get_allinone_services 保持一致，
    # 避免容器端口映射与脚本渲染 -port= 不一致。
    # 对照实例：port 从 svc 条目读取（对照展开时已写入
    # comparison.{role}.port 或 base_port+idx 递增）。
    if instance_role:
        port = int(svc.get("port", 9010))
    else:
        port = int(
            config.get("9n_predictor_port")
            or config.get("port")
            or predictor_svc.get("port", 9010)
            or 9010
        )

    # ctr_home: 9n-predictor 发布包根目录（容器内路径），解压后
    # bin/9n_predictor_server 在其下。home 字段配置在 allinone_services
    # 条目内（与 download_url 同级），顶层 ctr_home 保留向后兼容。
    ctr_home = _resolve_service_home(
        config, predictor_svc, defaults, output_file_path
    )

    # predictor_bins_path: 发布包解压到 ctr_home 下，bin/ 直接在其下，
    # 默认为空串。配置在 predictor 服务条目内，task YAML 顶层同名 key
    # 保留向后兼容。
    if "predictor_bins_path" in config:
        predictor_bins_path = config.get("predictor_bins_path")
    else:
        predictor_bins_path = predictor_svc.get(
            "predictor_bins_path", ""
        )

    # 完整二进制目录：predictor_bins_path 为空时直接用 ctr_home（无尾部斜杠）
    if predictor_bins_path:
        bin_path = "{}/{}".format(ctr_home, predictor_bins_path)
    else:
        bin_path = ctr_home

    # RUNTIME_DIR: 对照实例按实例名隔离运行时目录，避免 base/stage
    # 互相覆盖 conf/logs。基于 svc.name：对照展开实例名带 -{role}
    # 后缀（./9n_predictor-base / ./9n_predictor-stage）；匿名角色
    # （enabled=false 只部署 stage）实例名不带后缀，运行时目录保持
    # ./9n_predictor；非对照模式同（向后兼容）。
    if instance_role and svc:
        runtime_dir = f"./{svc.get('name', '9n_predictor')}"
    else:
        runtime_dir = "./9n_predictor"

    # JSF_ALIAS: predictor 向 JSF 注册中心注册的别名（-platform /
    # -jsf_protocol_server_alias / --jsf_alias 三处同值）。
    # 优先级：对照实例 svc 条目 jsf_alias > task YAML 顶层 jsf_alias >
    # 硬编码默认值（向后兼容）。
    jsf_alias = ""
    if instance_role:
        jsf_alias = str(svc.get("jsf_alias", "") or "").strip()
    if not jsf_alias:
        jsf_alias = str(config.get("jsf_alias", "") or "").strip()
    if not jsf_alias:
        jsf_alias = "pred-fundscale-unirank-ht-8layer-v6-2-test"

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
        # 运行时目录（对照实例按 role 隔离）
        "RUNTIME_DIR": runtime_dir,
        # JSF 注册别名（对照实例按 role 区分，回放 aalias/balias 对应）
        "JSF_ALIAS": jsf_alias,
    }


def _build_service_script_params(
    config, svc, defaults=None, output_file_path=None
):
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
        output_file_path: 任务输出目录（宿主机路径），home 为空时
            自动定位到 outputs 目录下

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
        params["PROXY_HOME"] = _resolve_service_home(
            config, svc, defaults, output_file_path
        )
        # MODEL_ID: routing.json/timeout.json 中模型路由的目标模型名，
        # 与 predictor 的 dict.conf 模型 ID 保持一致
        params["MODEL_ID"] = config.get(
            "served_model_name", config.get("model_id", "")
        )
    elif base_name == "9n_featureserver":
        params["FEATURESERVER_HOME"] = _resolve_service_home(
            config, svc, defaults, output_file_path
        )
        # MODEL_ID: fs_config.json 中 modelConfigs[].modelName，
        # 与 predictor/remoteps 的模型 ID 保持一致
        params["MODEL_ID"] = config.get(
            "served_model_name", config.get("model_id", "")
        )
        # MODEL_PATH: 模型数据目录，用于探测 feature_def.json 和 dags
        params["MODEL_PATH"] = config.get("model_path", "")
    elif base_name == "9n_remoteps":
        params["REMOTEPS_HOME"] = _resolve_service_home(
            config, svc, defaults, output_file_path
        )
        # MODEL_ID: version_manager.conf 中模型注册 ID，必须与 predictor
        # 写入 jimdb 的 model_id 一致（key 格式 business_domain:model_id）
        params["MODEL_ID"] = config.get(
            "served_model_name", config.get("model_id", "")
        )
        # 对照实例：MODEL_ID/MODEL_PATH 从 svc 条目读取
        # （对照展开时从 comparison.{role} 透传）
        instance_role = svc.get("instance_role", "")
        if instance_role:
            if svc.get("model_id"):
                params["MODEL_ID"] = svc["model_id"]
            if svc.get("model_path"):
                params["MODEL_PATH"] = svc["model_path"]
            else:
                params["MODEL_PATH"] = config.get("model_path", "")
        else:
            # 非对照展开的 remoteps（shared 模式单实例 / 匿名模式单实例 /
            # 普通部署）：MODEL_PATH 优先从 comparison 角色读取
            # （shared 模式从 base——共享 remoteps 的模型基准；
            # 匿名模式 enabled=false 从 stage），回退全局 model_path
            # （向后兼容），与 jimdb 指针 model_path 同源。
            params["MODEL_PATH"] = config.get("model_path", "")
            comp_enabled, comp_cfg = _get_comparison_config(config)
            if comp_enabled:
                base_cfg = comp_cfg.get("base") or {}
                if base_cfg.get("model_path"):
                    params["MODEL_PATH"] = str(base_cfg["model_path"])
            elif comp_cfg.get("stage"):
                stage_cfg = comp_cfg.get("stage") or {}
                if stage_cfg.get("model_path"):
                    params["MODEL_PATH"] = str(stage_cfg["model_path"])
        # PS_JSF_PREFIX: remoteps 向 JSF 注册中心注册的别名前缀，
        # 必须与 predictor dict.conf 中 ps_jsf_prefix 一致
        # （predictor 按 {ps_jsf_prefix}-{i}-{n} 发现 remoteps）。
        # 从 9n_remoteps_extensiable_param 解析（remoteps 定义自己的别名），
        # 回退 9n_predictor_extensiable_param（向后兼容），见 _resolve_ps_jsf_prefix。
        # force_test=True：remoteps 注册别名强制 test 标识（_ensure_test_suffix），
        # 防止与生产 PS 别名冲突（生产流量打到测试机器）。
        # 对照 separate 模式：前缀按 role 派生（{prefix}-base /
        # {prefix}-stage），base/stage predictor 各自发现对应 remoteps。
        ps_prefix = _resolve_ps_jsf_prefix(
            config, defaults=defaults, force_test=True
        )
        if instance_role:
            ps_prefix = f"{ps_prefix}-{instance_role}"
        params["PS_JSF_PREFIX"] = ps_prefix

        # RUNTIME_DIR_NAME: 运行时目录名（模板 RUNTIME_DIR="./{RUNTIME_DIR_NAME}"）。
        # 对照实例（instance_role 有值）：用实例名（9n_remoteps-base /
        # 9n_remoteps-base-0），role 后缀保证 base/stage 隔离，分片展开后
        # 实例名带 -{idx} 后缀保证多分片隔离；
        # 非对照实例：9n_remoteps-{SHARD_INDEX}（向后兼容，分片隔离）。
        if instance_role:
            params["RUNTIME_DIR_NAME"] = svc.get("name", "9n_remoteps")
        else:
            params["RUNTIME_DIR_NAME"] = (
                f"9n_remoteps-{params['SHARD_INDEX']}"
            )

    return params


def generate_ctr_script(
    config, output_file_path, output_file="start_ctr_serv.sh",
    template_name="ctr_predictor_template.sh", params=None,
    extensiable_param=None, svc=None,
):
    """生成 CTR 服务启动脚本。

    Args:
        config: 任务配置
        output_file_path: 脚本输出目录
        output_file: 输出脚本文件名
        template_name: 模板文件名（位于 xtask/serv_fmk/ctr_serv/）
        params: 模板占位符参数字典；None 时用 _build_script_params 构建
        extensiable_param: 扩展参数字典；None 时从 config 的
            9n_predictor_extensiable_param 读取。支持按配置文件分组
            （gflags/dict_conf 子字典，见 _split_extensiable_param），
            gflags 组透传到 gflags 文件，dict_conf 组渲染到 dict.conf
        svc: 服务条目 dict（对照展开后的实例）；None 时向后兼容。
            对照实例时传给 _build_script_params 按 instance_role 覆盖，
            且 separate 模式下 dict.conf ps_jsf_prefix 按实例派生

    Returns:
        (output_file_name, container_mapped_output_path)
    """
    from xtask.utils.container_manager import path_mapping_in_container

    if params is None:
        params = _build_script_params(config, output_file_path, svc=svc)
    if extensiable_param is None:
        # 角色级参数配置：instance_role 有值时从
        # comparison.{role}.extensiable_param 读取（完全独立，
        # 不回退全局 9n_predictor_extensiable_param）；非角色实例
        # 从全局读取（向后兼容）。
        instance_role = (svc or {}).get("instance_role", "")
        if instance_role:
            _comp_enabled, comp_cfg = _get_comparison_config(config)
            role_cfg = comp_cfg.get(instance_role) or {}
            extensiable_param = role_cfg.get("extensiable_param") or {}
        else:
            extensiable_param = config.get(
                "9n_predictor_extensiable_param", {}
            ) or {}

    # 扩展参数按目标配置文件分组：gflags 组透传到 gflags 文件
    # （sed/echo），dict_conf 组渲染到 dict.conf（JSON 片段，
    # DICT_CONF_EXTENSIBLE 占位符）。
    grouped_ext = _split_extensiable_param(extensiable_param)
    gflags_ext = grouped_ext.get("gflags", {})
    dict_conf_ext = dict(grouped_ext.get("dict_conf", {}))

    # 对照 separate 模式：base/stage 各自独立 remoteps，jimdb 版本指针
    # key 需区分（business_domain:model_id）。business_domain 不自动派生
    # -{role} 后缀，须通过 comparison.{role}.business_domain 显式配置
    # （透传到 svc 条目，与 jimdb 指针 key 同源；未配置时 jimdb 写指针
    # 阶段会报错，此处不覆盖保留 gflags 原值）。
    instance_role = (svc or {}).get("instance_role", "")
    if instance_role:
        comp_enabled, comp_cfg = _get_comparison_config(config)
        if (
            comp_enabled
            and _resolve_comparison_remoteps_mode(comp_cfg) == "separate"
        ):
            explicit_domain = str(
                svc.get("business_domain", "") or ""
            ).strip()
            if explicit_domain:
                gflags_ext["business_domain"] = explicit_domain

    # ps_jsf_prefix 反向读取：remoteps 部署时 predictor dict.conf 必须与
    # remoteps 注册别名同源（predictor 按 {ps_jsf_prefix}-{i}-{n} 发现
    # remoteps）。统一走 _resolve_ps_jsf_prefix（含 test 标识强制：remoteps
    # 注册别名不与生产冲突，predictor 同值发现），确保两服务别名始终一致。
    # localps 模式（连生产 PS，仅消费不注册）不覆盖，保留 predictor
    # 侧生产别名原值。
    # 对照 separate 模式：base/stage 各自独立 remoteps，别名前缀按
    # {prefix}-{role} 派生（与 _build_service_script_params remoteps 分支
    # 一致），predictor dict.conf 必须同值才能发现对应实例的 remoteps。
    if _is_remoteps_deployed(config):
        ps_prefix = _resolve_ps_jsf_prefix(config)
        instance_role = (svc or {}).get("instance_role", "")
        if instance_role:
            comp_enabled, comp_cfg = _get_comparison_config(config)
            if comp_enabled and _resolve_comparison_remoteps_mode(comp_cfg) == "separate":
                ps_prefix = f"{ps_prefix}-{instance_role}"
        dict_conf_ext["ps_jsf_prefix"] = ps_prefix

    params["DICT_CONF_EXTENSIBLE"] = _render_dict_conf_ext(dict_conf_ext)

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

    # 插入 gflags 扩展参数（9n_predictor_extensiable_param 的 gflags 组
    # 透传到 gflags 文件）。已存在的参数用 sed 原地更新（避免与
    # heredoc 基础配置重复），不存在的参数追加到末尾。
    # gflags 同 key 重复行取最后值，但重复行易造成混淆，原地更新更清晰。
    if gflags_ext:
        extense_lines = []
        for key, value in gflags_ext.items():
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
    - predictor: 9n_predictor_extensiable_param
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
    if not output_file_path:
        logging.error("output_file_path is required for ctr serv commands.")
        return []

    defaults = _load_ctr_config_defaults()
    services = get_allinone_services(task_config, defaults)
    if not services:
        logging.error("No CTR allinone services configured.")
        return []

    # 多机部署：从 deployment.instances 解析服务-主机映射。
    # instance 参数由 xLLM 多机路径传入，CTR 不使用（返回所有服务命令，
    # 由 scheduler 按服务名在对应主机容器中执行）。
    service_hosts = resolve_ctr_service_hosts(task_config)

    commands = []
    for svc in services:
        name = svc.get("name", "")
        base_name = svc.get("base_name", name)
        startup_command = svc.get("startup_command", "")
        script_template = svc.get("script_template", "")

        if svc.get("base_name", name) == "9n_predictor" and not startup_command:
            # predictor 服务：使用 predictor 模板生成启动脚本。
            # 传 svc 使对照实例（9n_predictor-base/stage）按 instance_role
            # 覆盖 model_path/device_ids/port/jsf_alias，且 separate 模式下
            # dict.conf ps_jsf_prefix 按实例派生。
            start_serv_script, script_path = generate_ctr_script(
                task_config, output_file_path,
                output_file=f"start_ctr_{name}.sh",
                svc=svc,
            )
            if not start_serv_script:
                logging.error(
                    "generate ctr script failed for service %s.", name
                )
                return []
            startup_cmd = (
                f"cd {script_path}; "
                f"bash {start_serv_script};"
            )
        elif script_template:
            # 模板服务（如 proxy）：使用指定模板生成启动脚本
            # 扩展参数按服务隔离：{base_name}_extensiable_param
            ext_param_key = f"{base_name}_extensiable_param"
            extensiable_param = task_config.get(ext_param_key) or {}

            params = _build_service_script_params(
                task_config, svc, output_file_path=output_file_path
            )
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
            startup_cmd = (
                f"cd {script_path}; "
                f"bash {start_serv_script};"
            )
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
            task_config, svc, defaults, output_file_path=output_file_path
        )

        # 多机部署：服务所在主机（空字符串表示本地）。
        # 对照实例（comparison.{role}.host 透传到 svc 条目）优先取
        # svc.host，支持 base/stage 部署到不同主机；未配置时回退
        # deployment.instances 的 base_name → host 映射。
        svc_host = ""
        if svc.get("host"):
            svc_host = str(svc["host"])
        elif service_hosts:
            host_value = service_hosts.get(base_name, "")
            svc_host = host_value.split(",")[0] if host_value else ""

        commands.append({
            "name": name,
            "base_name": base_name,
            "startup_cmd": startup_cmd,
            "download_cmd": download_cmd,
            "port": int(svc.get("port", 9010)),
            "ready_endpoint": svc.get("ready_endpoint", "brpc_metrics"),
            "image_name": svc.get("image_name", ""),
            "host": svc_host,
        })

    return commands


# ---------------------------------------------------------------------------
# jimdb 模型版本指针（predictor VVM 发现 remoteps）
# ---------------------------------------------------------------------------
def _resolve_jimdb_gflags(config):
    """从 extensiable_param.gflags 解析 jimdb 连接参数（space_id/token/cfs_url）。

    predictor 与 remoteps 模板 gflag 默认值一致（预发 space 28531），
    任一服务的 extensiable_param.gflags 覆盖即可生效。
    cfs_url 未配置时由 jimdb_tools 使用默认值（cfs.jim.jd.local）。

    Returns:
        tuple: (space_id, token, cfs_url)，未配置返回 (None, None, None)。
    """
    for ext_key in (
        "9n_predictor_extensiable_param", "9n_remoteps_extensiable_param"
    ):
        ext = config.get(ext_key) or {}
        grouped = _split_extensiable_param(ext)
        gflags = grouped.get("gflags", {})
        space_id = gflags.get("jimdb_space_id")
        token = gflags.get("jimdb_token")
        if space_id and token:
            cfs_url = gflags.get("jimdb_cfs_url")
            return str(space_id), str(token), str(cfs_url) if cfs_url else None
    # comparison 角色级 extensiable_param（新范式，predictor 参数内聚
    # 在 comparison.{role}.extensiable_param 时全局可能未配）
    _comp_enabled, comp_cfg = _get_comparison_config(config)
    for role in COMPARISON_ROLES:
        role_cfg = comp_cfg.get(role) or {}
        ext = role_cfg.get("extensiable_param") or {}
        grouped = _split_extensiable_param(ext)
        gflags = grouped.get("gflags", {})
        space_id = gflags.get("jimdb_space_id")
        token = gflags.get("jimdb_token")
        if space_id and token:
            cfs_url = gflags.get("jimdb_cfs_url")
            return str(space_id), str(token), str(cfs_url) if cfs_url else None
    return None, None, None


def _resolve_enable_vvm(config):
    """解析 predictor 是否启用 VVM（enable_vvm gflag）。

    从 9n_predictor_extensiable_param 解析（gflags 组或扁平形式）；
    新范式下 predictor 参数内聚在 comparison.{role}.extensiable_param
    时，从角色配置解析（任一角色启用即视为启用）。默认 false
    （enable_vvm=false 时 predictor 不读 jimdb）。
    """
    ext = config.get("9n_predictor_extensiable_param") or {}
    grouped = _split_extensiable_param(ext)
    gflags = grouped.get("gflags", {})
    if gflags.get("enable_vvm"):
        return True
    # comparison 角色级 extensiable_param（新范式）
    _comp_enabled, comp_cfg = _get_comparison_config(config)
    for role in COMPARISON_ROLES:
        role_cfg = comp_cfg.get(role) or {}
        role_ext = role_cfg.get("extensiable_param") or {}
        role_grouped = _split_extensiable_param(role_ext)
        role_gflags = role_grouped.get("gflags", {})
        if role_gflags.get("enable_vvm"):
            return True
    return False


def _resolve_business_domain(config):
    """解析 business_domain（jimdb key 前缀）。

    优先级：remoteps gflags → predictor gflags → "simple"。
    predictor 与 remoteps 必须一致，取任一即可。
    """
    for ext_key in (
        "9n_remoteps_extensiable_param", "9n_predictor_extensiable_param"
    ):
        ext = config.get(ext_key) or {}
        grouped = _split_extensiable_param(ext)
        gflags = grouped.get("gflags", {})
        domain = gflags.get("business_domain")
        if domain:
            return str(domain)
    return "simple"


def _resolve_role_business_domain(role_cfg):
    """解析角色级 business_domain（jimdb key 前缀）。

    新范式下参数配置内聚在 comparison.{role}.extensiable_param 中，
    business_domain 优先从 extensiable_param.gflags.business_domain
    读取；向后兼容 comparison.{role}.business_domain 顶层字段。

    Args:
        role_cfg: comparison.{role} 配置字典

    Returns:
        str: business_domain，未配置返回空字符串
    """
    if not isinstance(role_cfg, dict):
        return ""
    ext = role_cfg.get("extensiable_param") or {}
    grouped = _split_extensiable_param(ext)
    gflags = grouped.get("gflags", {})
    domain = str(gflags.get("business_domain", "") or "").strip()
    if domain:
        return domain
    return str(role_cfg.get("business_domain", "") or "").strip()


def _resolve_remoteps_shard_count(config, defaults=None):
    """解析 remoteps 分片数（jimdb 版本指针 shard_num 字段）。

    与 get_allinone_services 分片展开同源：
    9n_remoteps_shard_count（task YAML 便捷覆盖）→
    allinone_services 中 9n_remoteps 条目 shard_count → 1。
    """
    override = config.get("9n_remoteps_shard_count")
    if override:
        return int(override)
    if defaults is None:
        defaults = _load_ctr_config_defaults()
    services = (
        config.get("allinone_services")
        or defaults.get("allinone_services")
        or []
    )
    for svc in services:
        if svc.get("name") == "9n_remoteps":
            return int(svc.get("shard_count", 1) or 1)
    return 1


def _detect_version_dir(model_path):
    """从 CFS model_path 自动探测版本目录名（纯数字子目录取最大值）。

    LocalVersionManager 只认真实目录（DT_DIR）+ 纯数字命名作为版本号子目录，
    本函数采用相同规则扫描 model_path，取数值最大者（时间戳版本号越大越新）。

    控制机未挂载 CFS 时 model_path 不可达，返回 None 由调用方兜底。

    Args:
        model_path: CFS 模型根目录（如 /mnt/cfs/.../unirank-v2-8layer-combo-v6-online_ps）。

    Returns:
        str: 版本目录名（如 "20261025123225299"）；不可达或无数字目录返回 None。
    """
    if not model_path:
        return None
    try:
        if not os.path.isdir(model_path):
            return None
        candidates = [
            name for name in os.listdir(model_path)
            if name.isdigit() and os.path.isdir(os.path.join(model_path, name))
        ]
        if not candidates:
            return None
        return max(candidates, key=int)
    except OSError:
        return None


def _write_jimdb_pointer(
    client, business_domain, model_id, model_path, model_version, shard_num
):
    """写入并验证单个 jimdb 模型版本指针。

    version_dir 解析：model_version 显式配置 → 自动探测 model_path 下
    数字目录（取最大值）→ "1" 兜底。

    Args:
        client: JimdbModelVersionClient 实例（调用方负责创建/关闭）
        business_domain: jimdb key 前缀（对照 separate 模式为
          comparison.{role}.business_domain 显式值，必须配置）
        model_id: 模型 ID
        model_path: CFS 模型根目录（自动探测 version_dir 用）
        model_version: 显式版本目录名（空时自动探测）
        shard_num: remoteps 分片数

    Returns:
        bool: True=写入并验证成功
    """
    from xtask.serv_fmk.ctr_serv.jimdb_tools import build_jimdb_key

    version_dir = str(model_version or "")
    if not version_dir:
        detected = _detect_version_dir(model_path)
        if detected:
            version_dir = detected
            logging.info(
                "jimdb version pointer: auto-detected version_dir=%s from %s",
                version_dir, model_path,
            )
        else:
            version_dir = "1"
            logging.warning(
                "jimdb version pointer: model_version not configured and "
                "auto-detect failed (model_path=%s not accessible or no "
                "digit subdirs), defaulting to '1'", model_path,
            )

    key = build_jimdb_key(business_domain, model_id)
    ok = client.set_model_version(key, version_dir, shard_num=shard_num)
    if not ok:
        logging.error(
            "jimdb version pointer write failed: key=%s version=%s "
            "shard_num=%s", key, version_dir, shard_num,
        )
        return False
    # 写入后读回验证（确保 predictor 启动时可读到）
    verify = client.get_model_version(key)
    if verify is None:
        logging.error(
            "jimdb version pointer verify failed (get returned None): "
            "key=%s", key,
        )
        return False
    logging.info(
        "jimdb version pointer ready: key=%s version=%s shard_num=%s",
        key, version_dir, shard_num,
    )
    return True


def prepare_jimdb_version_pointer(config, defaults=None):
    """remoteps 部署前向 jimdb 写入模型版本指针（predictor VVM 发现用）。

    当任务部署 9n_remoteps 且 predictor 启用 VVM（enable_vvm=true）时，
    predictor 启动时从 jimdb 读取模型版本指针（key=business_domain:model_id）
    才能发现 remoteps。本函数在服务启动前自动写入该指针，替代手动前置。

    参数解析（与 _build_service_script_params 同源）：
      - model_id: served_model_name → model_id
      - business_domain: remoteps gflags → predictor gflags → "simple"
      - version_dir: model_version 配置 → 自动探测 model_path 下数字目录
        （取最大值，如时间戳版本 20261025123225299）→ "1" 兜底
      - shard_num: 9n_remoteps_shard_count → 服务条目 shard_count → 1
      - jimdb 连接: extensiable_param.gflags.jimdb_space_id/jimdb_token/
        jimdb_cfs_url 覆盖默认预发参数（space 28531，与模板 gflag 一致）

    对照部署（comparison 块）：
      - enabled=true + shared 模式（默认）：base/stage 共享同一
        remoteps，写单指针——从 comparison.base 读取 model_path/
        model_version/business_domain（base 为共享 remoteps 的模型
        基准），未配置字段回退全局（向后兼容）
      - enabled=true + separate 模式：base/stage 各自独立 remoteps，
        写两个指针——key 通过 comparison.{role}.extensiable_param.
        gflags.business_domain 显式区分（回退 comparison.{role}.
        business_domain 顶层字段；必须配置不回退全局，predictor
        gflags 需配置同值才能各自发现），version_dir 从
        comparison.{role}.model_path/model_version 探测
      - enabled=false（匿名模式，只部署 stage）：写单指针——从
        comparison.stage 读取 model_path/model_version/
        business_domain，business_domain 未配置回退全局

    Args:
        config: 任务 YAML 配置
        defaults: ctr_config.json 默认值（None 时自动加载）

    Returns:
        bool: True=写入成功或无需写入（未部署 remoteps / 未启用 VVM）；
        False=写入失败（model_id 缺失 / jimdb 不可达 / 验证失败）。
    """
    # 触发条件：部署 remoteps 且 predictor 启用 VVM
    if not _is_remoteps_deployed(config, defaults):
        return True
    if not _resolve_enable_vvm(config):
        logging.debug(
            "jimdb version pointer skipped: predictor enable_vvm is false."
        )
        return True

    model_id = config.get("served_model_name", config.get("model_id", ""))
    if not model_id:
        logging.error(
            "jimdb version pointer: model_id is empty "
            "(served_model_name/model_id not configured)."
        )
        return False

    business_domain = _resolve_business_domain(config)
    shard_num = _resolve_remoteps_shard_count(config, defaults)

    # jimdb 连接参数：extensiable_param 覆盖默认预发
    space_id, token, cfs_url = _resolve_jimdb_gflags(config)

    from xtask.serv_fmk.ctr_serv.jimdb_tools import JimdbModelVersionClient

    # 对照 separate 模式：base/stage 各自独立 remoteps，写两个 jimdb
    # 指针（key 用 comparison.{role}.business_domain 显式区分，必须
    # 显式配置不回退全局；version_dir 从
    # comparison.{role}.model_path/model_version 探测）。
    comp_enabled, comp_cfg = _get_comparison_config(config)
    separate = (
        comp_enabled
        and _resolve_comparison_remoteps_mode(comp_cfg) == "separate"
    )

    client = JimdbModelVersionClient(
        space_id=space_id, token=token, cfs_url=cfs_url
    )
    try:
        if separate:
            for role in COMPARISON_ROLES:
                role_cfg = comp_cfg.get(role) or {}
                role_domain = _resolve_role_business_domain(role_cfg)
                if not role_domain:
                    logging.error(
                        "jimdb version pointer: comparison.%s."
                        "extensiable_param.gflags.business_domain "
                        "(or business_domain) is not configured "
                        "(required in separate mode, no global "
                        "fallback).",
                        role,
                    )
                    return False
                role_model_path = str(
                    role_cfg.get("model_path")
                    or config.get("model_path", "")
                )
                role_model_version = str(role_cfg.get("model_version") or "")
                if not _write_jimdb_pointer(
                    client, role_domain, model_id,
                    role_model_path, role_model_version, shard_num,
                ):
                    return False
            return True
        if comp_enabled:
            # shared 模式：单指针，从 comparison.base 读取（base 为
            # 共享 remoteps 的模型基准），未配置字段回退全局（向后兼容）
            base_cfg = comp_cfg.get("base") or {}
            shared_domain = (
                _resolve_role_business_domain(base_cfg) or business_domain
            )
            shared_model_path = str(
                base_cfg.get("model_path")
                or config.get("model_path", "")
            )
            shared_model_version = str(base_cfg.get("model_version") or "")
            return _write_jimdb_pointer(
                client, shared_domain, model_id,
                shared_model_path, shared_model_version, shard_num,
            )
        if comp_cfg.get("stage"):
            # 匿名模式（enabled=false 只部署 stage）：单指针从
            # comparison.stage 读取，business_domain 未配置回退全局
            stage_cfg = comp_cfg.get("stage") or {}
            stage_domain = (
                _resolve_role_business_domain(stage_cfg) or business_domain
            )
            stage_model_path = str(
                stage_cfg.get("model_path")
                or config.get("model_path", "")
            )
            stage_model_version = str(stage_cfg.get("model_version") or "")
            return _write_jimdb_pointer(
                client, stage_domain, model_id,
                stage_model_path, stage_model_version, shard_num,
            )
        # 非对照：单指针（全局 model_path/model_version）
        return _write_jimdb_pointer(
            client, business_domain, model_id,
            config.get("model_path", ""),
            str(config.get("model_version") or ""),
            shard_num,
        )
    finally:
        client.close()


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

    # 多机部署：每个服务可能在不同主机上，按服务解析探测地址
    service_hosts = resolve_ctr_service_hosts(task_config)
    default_host = task_config.get("host_addr", "0.0.0.0")
    if default_host == "0.0.0.0":
        default_host = "127.0.0.1"
    ready_timeout = int(
        task_config.get("serving_ready_timeout")
        or task_config.get("serving_timeout")
        or 601
    )
    check_interval = int(task_config.get("ready_check_interval", 10) or 10)

    # 依次等待每个服务就绪
    for svc in services:
        name = svc.get("name", "")
        svc_base = svc.get("base_name", name)
        port = int(svc.get("port", 9010))
        endpoint = svc.get("ready_endpoint", "brpc_metrics")

        # 多机：优先 svc.host（comparison.{role}.host / {base_name}_host
        # 透传，对照 base/stage 异机时各自探测正确主机），回退
        # service_hosts 映射（deployment.instances / 角色主机聚合），
        # 均无则本地 default_host。
        svc_host = str(svc.get("host", "") or "").strip()
        if svc_host:
            host = svc_host
        else:
            host_value = service_hosts.get(svc_base, "")
            host = host_value.split(",")[0] if host_value else default_host

        logging.info(
            "Waiting for CTR service %s on %s:%s...", name, host, port,
        )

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