# -*- coding: utf-8 -*-
"""CTR jimdb 模型版本指针工具。

集成自 9n-onlineps jimdb_tools，用于向 jimdb 写入/查询/删除模型版本指针
（lightps.ModelVersionInCfgCenter PB 格式），使 predictor 能通过 VVM 机制
发现 remoteps 服务。

通过官方 jimdb-client SDK（CFS 服务发现）访问 jimdb，替代 redis-py 直连
proxy（proxy 对标准 SET 返回 "not support"）。SDK 用法::

    from jimdb_client.client import Client
    # space_id/token 必须传 str（SDK 内部调 .encode() 转 C 字符串）
    client = Client("28531", "3451446873081173308",
                    cfs_url="cfs.jim.jd.local", config_id=0)
    client.set(key, value)   # debug 日志可传 log_level=4

安装（仅内网 artifactory 可达）::

    pip install jimdb-client \\
        -i https://artifactory.jd.com/artifactory/api/pypi/libs-py-local/simple

连接参数默认与 ctr_predictor/ctr_remoteps 模板 gflag 一致（预发 space 28531），
可通过构造参数覆盖。key 格式为 ``business_domain:model_id``。

PB 序列化由 proto/model_version.proto 重新生成（protoc 29.3 + protobuf 5.x），
与 C++ 端 wire format 完全兼容（字段编号/类型/包名一致）。
"""

import logging
import time

try:
    from jimdb_client.client import Client as _JimdbSdkClient
except ImportError:  # 运行环境未安装 jimdb-client 包时允许模块导入，实际使用时报错降级
    _JimdbSdkClient = None

try:
    from google.protobuf import json_format
    from xtask.serv_fmk.ctr_serv.proto import model_version_pb2
except ImportError:  # 运行环境未安装 protobuf 包时允许模块导入，实际使用时降级报错
    json_format = None
    model_version_pb2 = None

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 默认连接参数（与 ctr_predictor/ctr_remoteps 模板 gflag 一致）
# ---------------------------------------------------------------------------
# 预发 jimdb space（jimdb_space_id=28531, jimdb_token=3451446873081173308）
JIMDB_PRE_SPACE_ID = 28531
JIMDB_PRE_TOKEN = "3451446873081173308"

# 生产 jimdb space（space_id=15181，默认不使用，需显式传入）
JIMDB_PROD_SPACE_ID = 15181
JIMDB_PROD_TOKEN = "2855592146199021307"

# CFS 服务发现地址（国内线上）
JIMDB_CFS_URL = "cfs.jim.jd.local"


def build_jimdb_key(business_domain, model_id):
    """构造 jimdb key。

    Args:
        business_domain: 业务域（如 "simple"）。
        model_id: 模型 ID（如 "unirank-v2-8layer-combo-v6-online"）。

    Returns:
        str: ``business_domain:model_id``
    """
    return "{}:{}".format(business_domain, model_id)


class JimdbModelVersionClient(object):
    """jimdb 模型版本指针客户端（官方 jimdb-client SDK）。

    封装 CFS 服务发现连接与 lightps.ModelVersionInCfgCenter PB 序列化，
    提供 set/get/delete 三个操作。

    Args:
        space_id: jimdb space ID（SDK 要求 str，内部会转 bytes），默认预发 28531。
        token: jimdb 认证 token（str），默认预发 token。
        cfs_url: CFS 服务发现地址，默认 cfs.jim.jd.local（国内线上）。
        config_id: SDK 配置 ID（int），默认 0。
        log_level: SDK 日志级别（int，debug=4），默认不设置。
    """

    def __init__(self, space_id=None, token=None, cfs_url=None,
                 config_id=0, log_level=None):
        # SDK CJimdbClient 内部对 space_id/token 调 .encode()，必须传 str；
        # config_id 经 CheckUtil.check_int、log_level 经 jimdb_log_level_set，必须传 int
        self.space_id = str(space_id) if space_id else str(JIMDB_PRE_SPACE_ID)
        self.token = str(token) if token else JIMDB_PRE_TOKEN
        self.cfs_url = cfs_url or JIMDB_CFS_URL
        self.config_id = int(config_id)
        self.log_level = int(log_level) if log_level is not None else None
        self._client = None

    # ------------------------------------------------------------------
    # 连接管理
    # ------------------------------------------------------------------
    def _get_client(self):
        """惰性创建 jimdb SDK 客户端（CFS 服务发现）。"""
        if self._client is not None:
            return self._client
        if _JimdbSdkClient is None:
            raise ImportError(
                "jimdb-client 包未安装，jimdb 功能不可用；"
                "请 pip install jimdb-client "
                "-i https://artifactory.jd.com/artifactory/api/pypi/libs-py-local/simple"
            )
        kwargs = {"cfs_url": self.cfs_url, "config_id": self.config_id}
        if self.log_level is not None:
            kwargs["log_level"] = self.log_level
        self._client = _JimdbSdkClient(
            self.space_id, self.token, **kwargs
        )
        return self._client

    def ping(self):
        """探测连接是否可用。

        Returns:
            bool: 连接成功返回 True。
        """
        try:
            client = self._get_client()
            ping_fn = getattr(client, "ping", None)
            if callable(ping_fn):
                return bool(ping_fn())
            # SDK 未提供 ping 时，客户端构造成功即视为可达
            return True
        except Exception as exc:  # noqa: BLE001 - 含 SDK 缺失/连接失败等
            logger.warning("jimdb ping failed (space=%s cfs=%s): %s",
                           self.space_id, self.cfs_url, exc)
            return False

    def close(self):
        """释放 SDK 客户端连接。"""
        if self._client is not None:
            try:
                close_fn = getattr(self._client, "close", None)
                if callable(close_fn):
                    close_fn()
            except Exception as exc:  # noqa: BLE001
                logger.debug("jimdb client close error: %s", exc)
            self._client = None

    # ------------------------------------------------------------------
    # PB 构建
    # ------------------------------------------------------------------
    @staticmethod
    def build_version_message(version_dir, shard_num=1, track_ts=None):
        """构建 ModelVersionInCfgCenter 消息。

        Args:
            version_dir: CFS 版本目录名（同时写入 version 和 path 字段）。
            shard_num: 分片数，默认 1。
            track_ts: 版本跟踪时间戳（Unix 秒），默认当前时间。

        Returns:
            model_version_pb2.ModelVersionInCfgCenter
        """
        if model_version_pb2 is None:
            raise ImportError(
                "protobuf 包未安装，jimdb 版本指针功能不可用；"
                "请 pip install protobuf"
            )
        if track_ts is None:
            track_ts = int(time.time())
        msg = model_version_pb2.ModelVersionInCfgCenter()
        msg.serving_version.major_version.version = str(version_dir)
        msg.serving_version.major_version.path = str(version_dir)
        msg.serving_version.track_ts.seconds = int(track_ts)
        msg.shard_num = int(shard_num)
        return msg

    # ------------------------------------------------------------------
    # set / get / delete
    # ------------------------------------------------------------------
    def set_model_version(self, key, version_dir, shard_num=1, track_ts=None):
        """写入模型版本指针。

        Args:
            key: jimdb key（``business_domain:model_id``）。
            version_dir: CFS 版本目录名。
            shard_num: 分片数，默认 1。
            track_ts: 版本跟踪时间戳（Unix 秒），默认当前时间。

        Returns:
            bool: 写入成功返回 True。
        """
        try:
            msg = self.build_version_message(version_dir, shard_num, track_ts)
        except ImportError as exc:
            logger.error("jimdb set %s failed: %s", key, exc)
            return False
        return self.set_model_version_pb(key, msg)

    def set_model_version_from_json(self, key, json_config):
        """从 JSON dict 写入模型版本指针（兼容 9n jimdb_tools set 脚本格式）。

        JSON 格式（camelCase）::

            {
                "servingVersion": {
                    "majorVersion": {"version": "1", "path": "1"},
                    "incVersions": [],
                    "trackTs": {"seconds": "1719554400"}
                },
                "backupVersion": {},
                "shardNum": "1"
            }

        Args:
            key: jimdb key。
            json_config: dict，符合上述格式。

        Returns:
            bool: 写入成功返回 True。
        """
        if model_version_pb2 is None or json_format is None:
            logger.error(
                "jimdb set %s failed: protobuf 包未安装，jimdb 版本指针功能不可用；"
                "请 pip install protobuf", key,
            )
            return False
        msg = model_version_pb2.ModelVersionInCfgCenter()
        json_format.ParseDict(json_config, msg)
        return self.set_model_version_pb(key, msg)

    def set_model_version_pb(self, key, message):
        """写入已构建的 ModelVersionInCfgCenter 消息。

        Args:
            key: jimdb key。
            message: model_version_pb2.ModelVersionInCfgCenter 实例。

        Returns:
            bool: 写入成功返回 True。
        """
        try:
            pb_data = message.SerializeToString()
            result = self._get_client().set(key, pb_data)
            logger.info("jimdb set %s -> version=%s shard_num=%s (result=%s)",
                        key,
                        message.serving_version.major_version.version,
                        message.shard_num, result)
            # SDK set 响应经 parse_to_bool 解析（OK→True / NIL→False）
            return bool(result)
        except Exception as exc:  # noqa: BLE001 - 含 SDK 缺失/连接失败等
            logger.error("jimdb set %s failed: %s", key, exc)
            return False

    def get_model_version(self, key):
        """查询模型版本指针。

        Args:
            key: jimdb key。

        Returns:
            dict: camelCase JSON 格式的版本信息；key 不存在或出错返回 None。
        """
        try:
            if model_version_pb2 is None or json_format is None:
                raise ImportError(
                    "protobuf 包未安装，jimdb 版本指针功能不可用；"
                    "请 pip install protobuf"
                )
            raw = self._get_client().get(key)
            if raw is None:
                logger.info("jimdb get %s: key not found.", key)
                return None
            if isinstance(raw, str):
                # SDK 以 str 返回时按 latin-1 还原原始字节（PB 二进制安全）
                raw = raw.encode("latin-1")
            msg = model_version_pb2.ModelVersionInCfgCenter()
            msg.ParseFromString(raw)
            return json_format.MessageToDict(msg)
        except Exception as exc:  # noqa: BLE001 - 含 SDK 缺失/连接失败等
            logger.error("jimdb get %s failed: %s", key, exc)
            return None

    def delete_model_version(self, key):
        """删除模型版本指针。

        Args:
            key: jimdb key。

        Returns:
            bool: 删除成功（key 存在且被删除）返回 True。
        """
        try:
            result = self._get_client().delete(key)
            logger.info("jimdb delete %s (deleted=%s)", key, result)
            return bool(result)
        except Exception as exc:  # noqa: BLE001 - 含 SDK 缺失/连接失败等
            logger.error("jimdb delete %s failed: %s", key, exc)
            return False