# -*- coding: utf-8 -*-
"""jimdb_tools 单元测试。

覆盖：
- build_jimdb_key / build_version_message 基础函数
- PB 字段定义与 9n C++ 端（老 proto）一致性（wire format 兼容性保证）
- set/get/delete 操作（mock redis）
- JSON 格式兼容（与 9n jimdb_tools set 脚本相同的 camelCase 格式）
- 错误处理（redis 异常不抛出，返回 False/None）
- 连接参数默认值与覆盖
"""

import unittest
from unittest import mock

import redis

from xtask.serv_fmk.ctr_serv.jimdb_tools import (
    JIMDB_PRE_HOST,
    JIMDB_PRE_PASSWORD,
    JIMDB_PRE_PORT,
    JimdbModelVersionClient,
    build_jimdb_key,
)
from xtask.serv_fmk.ctr_serv.proto import model_version_pb2


class TestBuildJimdbKey(unittest.TestCase):
    def test_basic_format(self):
        self.assertEqual(
            build_jimdb_key("simple", "unirank-v2-8layer-combo-v6-online"),
            "simple:unirank-v2-8layer-combo-v6-online",
        )

    def test_single_colon(self):
        """model_id 含冒号时只拼接一次（business_domain 在前）。"""
        self.assertEqual(build_jimdb_key("dm", "a:b"), "dm:a:b")


class TestBuildVersionMessage(unittest.TestCase):
    def test_fields_populated(self):
        msg = JimdbModelVersionClient.build_version_message(
            "v2", shard_num=2, track_ts=1719554400
        )
        self.assertEqual(msg.serving_version.major_version.version, "v2")
        self.assertEqual(msg.serving_version.major_version.path, "v2")
        self.assertEqual(msg.serving_version.track_ts.seconds, 1719554400)
        self.assertEqual(msg.shard_num, 2)
        # backup_version 未设置（proto3 默认空消息）
        self.assertFalse(msg.HasField("backup_version"))

    def test_defaults(self):
        """shard_num 默认 1，track_ts 默认当前时间。"""
        before = __import__("time").time()
        msg = JimdbModelVersionClient.build_version_message("1")
        after = __import__("time").time()
        self.assertEqual(msg.shard_num, 1)
        self.assertTrue(before - 1 <= msg.serving_version.track_ts.seconds <= after + 1)

    def test_version_dir_coerced_to_str(self):
        """version_dir 传入 int 时自动转 str（LocalVersionManager 版本目录为纯数字）。"""
        msg = JimdbModelVersionClient.build_version_message(1, track_ts=1719554400)
        self.assertEqual(msg.serving_version.major_version.version, "1")
        self.assertEqual(msg.serving_version.major_version.path, "1")

    def test_serialized_bytes_golden(self):
        """序列化输出与已知正确值一致（wire format 回归保护）。

        golden 值由 protoc 29.3 + protobuf 5.29.6 生成并人工核对字段编码：
        0a10 0a06 0a01 31 1201 31 1a06 08e0a2f9b306 1801
        = serving_version{major_version{version:"1" path:"1"} track_ts{seconds:1719554400}} shard_num:1
        """
        msg = JimdbModelVersionClient.build_version_message(
            "1", shard_num=1, track_ts=1719554400
        )
        self.assertEqual(
            msg.SerializeToString().hex(),
            "0a100a060a01311201311a0608e0a2f9b3061801",
        )


class TestWireFormatCompat(unittest.TestCase):
    """验证 PB 字段定义与 9n C++ 端（老 proto）完全一致。

    wire format 兼容性的本质保证：package 名、消息名、字段编号、字段类型
    必须与 C++ 端编译的 model_version_mgmt_service.proto 一致。
    以下断言值从 9n-onlineps 老 pb2.py 的 serialized_pb 逐字段还原核对。
    """

    def test_package_name(self):
        self.assertEqual(
            model_version_pb2.ModelVersionInCfgCenter.DESCRIPTOR.file.package,
            "lightps",
        )

    def test_model_version_in_cfg_center_fields(self):
        desc = model_version_pb2.ModelVersionInCfgCenter.DESCRIPTOR
        f = desc.fields_by_name["serving_version"]
        self.assertEqual(f.number, 1)
        self.assertEqual(f.type, f.TYPE_MESSAGE)
        self.assertEqual(f.message_type.full_name, "lightps.ModelVersionInfo")
        f = desc.fields_by_name["backup_version"]
        self.assertEqual(f.number, 2)
        self.assertEqual(f.type, f.TYPE_MESSAGE)
        self.assertEqual(f.message_type.full_name, "lightps.ModelVersionInfo")
        f = desc.fields_by_name["shard_num"]
        self.assertEqual(f.number, 3)
        self.assertEqual(f.type, f.TYPE_INT32)

    def test_model_version_info_fields(self):
        desc = model_version_pb2.ModelVersionInfo.DESCRIPTOR
        f = desc.fields_by_name["major_version"]
        self.assertEqual(f.number, 1)
        self.assertEqual(f.type, f.TYPE_MESSAGE)
        self.assertEqual(f.message_type.full_name, "lightps.VersionInfo")
        f = desc.fields_by_name["inc_versions"]
        self.assertEqual(f.number, 2)
        self.assertEqual(f.type, f.TYPE_MESSAGE)
        self.assertEqual(f.label, f.LABEL_REPEATED)
        f = desc.fields_by_name["track_ts"]
        self.assertEqual(f.number, 3)
        self.assertEqual(f.type, f.TYPE_MESSAGE)
        self.assertEqual(f.message_type.full_name, "lightps.Timestamp")
        f = desc.fields_by_name["term"]
        self.assertEqual(f.number, 4)
        self.assertEqual(f.type, f.TYPE_UINT64)

    def test_version_info_fields(self):
        desc = model_version_pb2.VersionInfo.DESCRIPTOR
        f = desc.fields_by_name["version"]
        self.assertEqual(f.number, 1)
        self.assertEqual(f.type, f.TYPE_STRING)
        f = desc.fields_by_name["path"]
        self.assertEqual(f.number, 2)
        self.assertEqual(f.type, f.TYPE_STRING)

    def test_timestamp_fields(self):
        desc = model_version_pb2.Timestamp.DESCRIPTOR
        f = desc.fields_by_name["seconds"]
        self.assertEqual(f.number, 1)
        self.assertEqual(f.type, f.TYPE_INT64)
        f = desc.fields_by_name["nanos"]
        self.assertEqual(f.number, 2)
        self.assertEqual(f.type, f.TYPE_INT32)


class TestJimdbClientOps(unittest.TestCase):
    """set/get/delete 操作（mock redis 客户端）。"""

    def _make_client_with_mock(self):
        client = JimdbModelVersionClient()
        mock_redis = mock.MagicMock()
        client._client = mock_redis
        return client, mock_redis

    def test_set_model_version(self):
        client, mock_redis = self._make_client_with_mock()
        mock_redis.set.return_value = True
        ok = client.set_model_version(
            "simple:model_a", "1", shard_num=1, track_ts=1719554400
        )
        self.assertTrue(ok)
        mock_redis.set.assert_called_once()
        key, value = mock_redis.set.call_args[0]
        self.assertEqual(key, "simple:model_a")
        # 写入的 bytes 可被反序列化为正确的 PB
        msg = model_version_pb2.ModelVersionInCfgCenter()
        msg.ParseFromString(value)
        self.assertEqual(msg.serving_version.major_version.version, "1")
        self.assertEqual(msg.serving_version.major_version.path, "1")
        self.assertEqual(msg.serving_version.track_ts.seconds, 1719554400)
        self.assertEqual(msg.shard_num, 1)

    def test_get_model_version(self):
        client, mock_redis = self._make_client_with_mock()
        msg = JimdbModelVersionClient.build_version_message(
            "2", shard_num=1, track_ts=1719554400
        )
        mock_redis.get.return_value = msg.SerializeToString()
        result = client.get_model_version("simple:model_a")
        self.assertEqual(result["servingVersion"]["majorVersion"]["version"], "2")
        self.assertEqual(result["servingVersion"]["majorVersion"]["path"], "2")
        self.assertEqual(result["servingVersion"]["trackTs"]["seconds"], "1719554400")
        self.assertEqual(result["shardNum"], 1)

    def test_get_model_version_not_found(self):
        client, mock_redis = self._make_client_with_mock()
        mock_redis.get.return_value = None
        self.assertIsNone(client.get_model_version("simple:missing"))

    def test_delete_model_version(self):
        client, mock_redis = self._make_client_with_mock()
        mock_redis.delete.return_value = 1
        self.assertTrue(client.delete_model_version("simple:model_a"))
        mock_redis.delete.assert_called_once_with("simple:model_a")

    def test_delete_model_version_not_found(self):
        client, mock_redis = self._make_client_with_mock()
        mock_redis.delete.return_value = 0
        self.assertFalse(client.delete_model_version("simple:missing"))

    def test_set_from_json(self):
        """JSON 格式与 9n jimdb_tools set 脚本兼容（camelCase，字符串数字）。"""
        client, mock_redis = self._make_client_with_mock()
        mock_redis.set.return_value = True
        json_cfg = {
            "servingVersion": {
                "majorVersion": {"version": "3", "path": "3"},
                "incVersions": [],
                "trackTs": {"seconds": "1719554400"},
            },
            "backupVersion": {},
            "shardNum": "1",
        }
        self.assertTrue(
            client.set_model_version_from_json("simple:model_a", json_cfg)
        )
        key, value = mock_redis.set.call_args[0]
        msg = model_version_pb2.ModelVersionInCfgCenter()
        msg.ParseFromString(value)
        self.assertEqual(msg.serving_version.major_version.version, "3")
        # JSON 字符串 "1" 被解析为 int32 1
        self.assertEqual(msg.shard_num, 1)

    def test_set_get_roundtrip(self):
        """set 写入的 bytes 可被 get 读回并还原为等价 JSON。"""
        client, mock_redis = self._make_client_with_mock()
        mock_redis.set.return_value = True
        client.set_model_version(
            "simple:rt", "5", shard_num=1, track_ts=1719554400
        )
        stored = mock_redis.set.call_args[0][1]
        mock_redis.get.return_value = stored
        result = client.get_model_version("simple:rt")
        self.assertEqual(result["servingVersion"]["majorVersion"]["version"], "5")
        self.assertEqual(result["shardNum"], 1)


class TestJimdbClientErrorHandling(unittest.TestCase):
    """redis 异常不抛出，返回 False/None。"""

    def _make_client_with_mock(self):
        client = JimdbModelVersionClient()
        mock_redis = mock.MagicMock()
        client._client = mock_redis
        return client, mock_redis

    def test_set_error_returns_false(self):
        client, mock_redis = self._make_client_with_mock()
        mock_redis.set.side_effect = redis.RedisError("connection refused")
        self.assertFalse(client.set_model_version("simple:model_a", "1"))

    def test_get_error_returns_none(self):
        client, mock_redis = self._make_client_with_mock()
        mock_redis.get.side_effect = redis.RedisError("timeout")
        self.assertIsNone(client.get_model_version("simple:model_a"))

    def test_delete_error_returns_false(self):
        client, mock_redis = self._make_client_with_mock()
        mock_redis.delete.side_effect = redis.RedisError("timeout")
        self.assertFalse(client.delete_model_version("simple:model_a"))

    def test_ping_error_returns_false(self):
        client, mock_redis = self._make_client_with_mock()
        mock_redis.ping.side_effect = redis.RedisError("refused")
        self.assertFalse(client.ping())


class TestJimdbClientConfig(unittest.TestCase):
    """连接参数默认值与覆盖。"""

    def test_default_params_match_template_gflag(self):
        """默认参数与 ctr_predictor/ctr_remoteps 模板 gflag 一致（space 28531）。"""
        c = JimdbModelVersionClient()
        self.assertEqual(c.host, JIMDB_PRE_HOST)
        self.assertEqual(c.port, JIMDB_PRE_PORT)
        self.assertEqual(c.password, JIMDB_PRE_PASSWORD)
        self.assertIn("28531", JIMDB_PRE_PASSWORD)

    def test_custom_params(self):
        c = JimdbModelVersionClient(host="h1", port="6379", password="jim://t/s")
        self.assertEqual(c.host, "h1")
        self.assertEqual(c.port, 6379)
        self.assertEqual(c.password, "jim://t/s")

    def test_lazy_connection(self):
        """构造时不创建连接，首次操作才创建。"""
        c = JimdbModelVersionClient()
        self.assertIsNone(c._client)
        mock_redis = mock.MagicMock()
        mock_redis.get.return_value = None
        c._client = mock_redis
        c.get_model_version("k")
        mock_redis.get.assert_called_once_with("k")

    def test_close_resets_client(self):
        c = JimdbModelVersionClient()
        pool_mock = mock.MagicMock()
        c._pool = pool_mock
        c._client = mock.MagicMock()
        c.close()
        pool_mock.disconnect.assert_called_once()
        self.assertIsNone(c._pool)
        self.assertIsNone(c._client)


if __name__ == "__main__":
    unittest.main()