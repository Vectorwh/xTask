# -*- coding: utf-8 -*-
"""CTR jimdb 模型版本指针工具。

集成自 9n-onlineps jimdb_tools，用于向 jimdb 写入/查询/删除模型版本指针
（lightps.ModelVersionInCfgCenter PB 格式），使 predictor 能通过 VVM 机制
发现 remoteps 服务。

连接参数默认与 ctr_predictor/ctr_remoteps 模板 gflag 一致（预发 space 28531），
可通过构造参数覆盖。key 格式为 ``business_domain:model_id``。

PB 序列化由 proto/model_version.proto 重新生成（protoc 29.3 + protobuf 5.x），
与 C++ 端 wire format 完全兼容（字段编号/类型/包名一致）。
"""

import logging
import time

try:
    import redis
except ImportError:  # 运行环境未安装 redis 包时允许模块导入，实际使用时报错降级
    redis = None

try:
    from google.protobuf import json_format
    from xtask.serv_fmk.ctr_serv.proto import model_version_pb2
except ImportError:  # 运行环境未安装 protobuf 包时允许模块导入，实际使用时降级报错
    json_format = None
    model_version_pb2 = None

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 默认连接参数
# ---------------------------------------------------------------------------
# 预发 jimdb proxy（与 ctr_predictor/ctr_remoteps 模板 gflag 一致：
# jimdb_space_id=28531, jimdb_token=3451446873081173308）
JIMDB_PRE_HOST = "ap2.jd.local"
JIMDB_PRE_PORT = 5360
JIMDB_PRE_PASSWORD = "jim://3451446873081173308/28531"

# 生产 jimdb proxy（space_id=15181，默认不使用，需显式传入）
JIMDB_PROD_HOST = "ap2.jd.local"
JIMDB_PROD_PORT = 5360
JIMDB_PROD_PASSWORD = "jim://2855592146199021307/15181"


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
    """jimdb 模型版本指针客户端。

    封装 redis 连接与 lightps.ModelVersionInCfgCenter PB 序列化，
    提供 set/get/delete 三个操作。

    Args:
        host: jimdb proxy 地址，默认预发 ap2.jd.local。
        port: jimdb proxy 端口，默认 5360。
        password: jimdb 认证串，格式 ``jim://<token>/<space_id>``，
            默认预发 space 28531（与模板 gflag 一齐）。
    """

    def __init__(self, host=None, port=None, password=None):
        self.host = host or JIMDB_PRE_HOST
        self.port = int(port) if port else JIMDB_PRE_PORT
        self.password = password or JIMDB_PRE_PASSWORD
        self._pool = None
        self._client = None

    # ------------------------------------------------------------------
    # 连接管理
    # ------------------------------------------------------------------
    def _get_client(self):
        """惰性创建 redis 客户端（ConnectionPool + StrictRedis）。"""
        if redis is None:
            raise ImportError(
                "redis 包未安装，jimdb 功能不可用；"
                "请 pip install redis 或忽略此告警（不影响主流程）"
            )
        if self._client is None:
            self._pool = redis.ConnectionPool(
                host=self.host, port=self.port, password=self.password
            )
            self._client = redis.StrictRedis(connection_pool=self._pool)
        return self._client

    def ping(self):
        """探测连接是否可用。

        Returns:
            bool: 连接成功返回 True。
        """
        try:
            return self._get_client().ping()
        except Exception as exc:  # noqa: BLE001 - 含 redis 缺失/连接失败等
            logger.warning("jimdb ping failed (%s:%s): %s",
                           self.host, self.port, exc)
            return False

    def close(self):
        """释放连接池。"""
        if self._pool is not None:
            self._pool.disconnect()
            self._pool = None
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
            return bool(result)
        except Exception as exc:  # noqa: BLE001 - 含 redis 缺失/连接失败等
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
            msg = model_version_pb2.ModelVersionInCfgCenter()
            msg.ParseFromString(raw)
            return json_format.MessageToDict(msg)
        except Exception as exc:  # noqa: BLE001 - 含 redis 缺失/连接失败等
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
        except Exception as exc:  # noqa: BLE001 - 含 redis 缺失/连接失败等
            logger.error("jimdb delete %s failed: %s", key, exc)
            return False