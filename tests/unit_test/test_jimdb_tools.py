# -*- coding: utf-8 -*-
"""jimdb_tools 单元测试。

覆盖：
- build_jimdb_key / build_version_message 基础函数
- PB 字段定义与 9n C++ 端（老 proto）一致性（wire format 兼容性保证）
- set/get/delete 操作（mock jimdb-client SDK 客户端）
- JSON 格式兼容（与 9n jimdb_tools set 脚本相同的 camelCase 格式）
- 错误处理（SDK 异常不抛出，返回 False/None）
- 连接参数默认值与覆盖（space_id/token/cfs_url）
"""

import unittest
from unittest import mock

import pytest
pytest.importorskip("google.protobuf")

from xtask.serv_fmk.ctr_serv.jimdb_tools import (
    JIMDB_CFS_URL,
    JIMDB_PRE_SPACE_ID,
    JIMDB_PRE_TOKEN,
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
    """set/get/delete 操作（mock jimdb-client SDK 客户端）。"""

    def _make_client_with_mock(self):
        client = JimdbModelVersionClient()
        mock_sdk = mock.MagicMock()
        client._client = mock_sdk
        return client, mock_sdk

    def test_set_model_version(self):
        client, mock_sdk = self._make_client_with_mock()
        mock_sdk.set.return_value = True
        ok = client.set_model_version(
            "simple:model_a", "1", shard_num=1, track_ts=1719554400
        )
        self.assertTrue(ok)
        mock_sdk.set.assert_called_once()
        key, value = mock_sdk.set.call_args[0]
        self.assertEqual(key, "simple:model_a")
        # 写入的 bytes 可被反序列化为正确的 PB
        msg = model_version_pb2.ModelVersionInCfgCenter()
        msg.ParseFromString(value)
        self.assertEqual(msg.serving_version.major_version.version, "1")
        self.assertEqual(msg.serving_version.major_version.path, "1")
        self.assertEqual(msg.serving_version.track_ts.seconds, 1719554400)
        self.assertEqual(msg.shard_num, 1)

    def test_set_model_version_result_none_treated_as_failure(self):
        """SDK set 返回 None（非预期，parse_to_bool 正常只返回 True/False）时视为失败。"""
        client, mock_sdk = self._make_client_with_mock()
        mock_sdk.set.return_value = None
        self.assertFalse(client.set_model_version("simple:model_a", "1"))

    def test_set_model_version_result_false_treated_as_failure(self):
        """SDK set 返回 False 时视为失败。"""
        client, mock_sdk = self._make_client_with_mock()
        mock_sdk.set.return_value = False
        self.assertFalse(client.set_model_version("simple:model_a", "1"))

    def test_get_model_version(self):
        client, mock_sdk = self._make_client_with_mock()
        msg = JimdbModelVersionClient.build_version_message(
            "2", shard_num=1, track_ts=1719554400
        )
        mock_sdk.get.return_value = msg.SerializeToString()
        result = client.get_model_version("simple:model_a")
        self.assertEqual(result["servingVersion"]["majorVersion"]["version"], "2")
        self.assertEqual(result["servingVersion"]["majorVersion"]["path"], "2")
        self.assertEqual(result["servingVersion"]["trackTs"]["seconds"], "1719554400")
        self.assertEqual(result["shardNum"], 1)

    def test_get_model_version_str_response(self):
        """SDK 以 str 返回 PB bytes 时按 latin-1 还原。"""
        client, mock_sdk = self._make_client_with_mock()
        msg = JimdbModelVersionClient.build_version_message(
            "7", shard_num=1, track_ts=1719554400
        )
        mock_sdk.get.return_value = msg.SerializeToString().decode("latin-1")
        result = client.get_model_version("simple:model_a")
        self.assertEqual(result["servingVersion"]["majorVersion"]["version"], "7")

    def test_get_model_version_not_found(self):
        client, mock_sdk = self._make_client_with_mock()
        mock_sdk.get.return_value = None
        self.assertIsNone(client.get_model_version("simple:missing"))

    def test_delete_model_version(self):
        client, mock_sdk = self._make_client_with_mock()
        mock_sdk.delete.return_value = 1
        self.assertTrue(client.delete_model_version("simple:model_a"))
        mock_sdk.delete.assert_called_once_with("simple:model_a")

    def test_delete_model_version_not_found(self):
        client, mock_sdk = self._make_client_with_mock()
        mock_sdk.delete.return_value = 0
        self.assertFalse(client.delete_model_version("simple:missing"))

    def test_set_from_json(self):
        """JSON 格式与 9n jimdb_tools set 脚本兼容（camelCase，字符串数字）。"""
        client, mock_sdk = self._make_client_with_mock()
        mock_sdk.set.return_value = True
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
        key, value = mock_sdk.set.call_args[0]
        msg = model_version_pb2.ModelVersionInCfgCenter()
        msg.ParseFromString(value)
        self.assertEqual(msg.serving_version.major_version.version, "3")
        # JSON 字符串 "1" 被解析为 int32 1
        self.assertEqual(msg.shard_num, 1)

    def test_set_get_roundtrip(self):
        """set 写入的 bytes 可被 get 读回并还原为等价 JSON。"""
        client, mock_sdk = self._make_client_with_mock()
        mock_sdk.set.return_value = True
        client.set_model_version(
            "simple:rt", "5", shard_num=1, track_ts=1719554400
        )
        stored = mock_sdk.set.call_args[0][1]
        mock_sdk.get.return_value = stored
        result = client.get_model_version("simple:rt")
        self.assertEqual(result["servingVersion"]["majorVersion"]["version"], "5")
        self.assertEqual(result["shardNum"], 1)


class TestJimdbClientErrorHandling(unittest.TestCase):
    """SDK 异常不抛出，返回 False/None。"""

    def _make_client_with_mock(self):
        client = JimdbModelVersionClient()
        mock_sdk = mock.MagicMock()
        client._client = mock_sdk
        return client, mock_sdk

    def test_set_error_returns_false(self):
        client, mock_sdk = self._make_client_with_mock()
        mock_sdk.set.side_effect = RuntimeError("connection refused")
        self.assertFalse(client.set_model_version("simple:model_a", "1"))

    def test_get_error_returns_none(self):
        client, mock_sdk = self._make_client_with_mock()
        mock_sdk.get.side_effect = RuntimeError("timeout")
        self.assertIsNone(client.get_model_version("simple:model_a"))

    def test_delete_error_returns_false(self):
        client, mock_sdk = self._make_client_with_mock()
        mock_sdk.delete.side_effect = RuntimeError("timeout")
        self.assertFalse(client.delete_model_version("simple:model_a"))

    def test_ping_error_returns_false(self):
        client, mock_sdk = self._make_client_with_mock()
        mock_sdk.ping.side_effect = RuntimeError("refused")
        self.assertFalse(client.ping())

    def test_ping_without_sdk_ping_method(self):
        """SDK 未提供 ping 方法时，客户端构造成功即视为可达。"""
        client, mock_sdk = self._make_client_with_mock()
        del mock_sdk.ping
        self.assertTrue(client.ping())


class TestJimdbClientConfig(unittest.TestCase):
    """连接参数默认值与覆盖（space_id/token/cfs_url）。"""

    def test_default_params_match_template_gflag(self):
        """默认参数与 ctr_predictor/ctr_remoteps 模板 gflag 一致（预发 space 28531）。

        SDK CJimdbClient 对 space_id 调 .encode()，必须传 str，故统一存 str。
        """
        c = JimdbModelVersionClient()
        self.assertEqual(c.space_id, str(JIMDB_PRE_SPACE_ID))
        self.assertEqual(c.space_id, "28531")
        self.assertIsInstance(c.space_id, str)
        self.assertEqual(c.token, JIMDB_PRE_TOKEN)
        self.assertEqual(c.cfs_url, JIMDB_CFS_URL)
        self.assertEqual(c.cfs_url, "cfs.jim.jd.local")

    def test_custom_params(self):
        c = JimdbModelVersionClient(
            space_id=15181, token="2855592146199021307", cfs_url="test.cfs.jim.jd.local"
        )
        self.assertEqual(c.space_id, "15181")
        self.assertIsInstance(c.space_id, str)
        self.assertEqual(c.token, "2855592146199021307")
        self.assertEqual(c.cfs_url, "test.cfs.jim.jd.local")

    def test_space_id_int_coerced_to_str(self):
        """space_id 传入 int 时自动转 str（SDK __init__ 对 space_id 调 .encode()）。"""
        c = JimdbModelVersionClient(space_id=15181)
        self.assertEqual(c.space_id, "15181")
        self.assertIsInstance(c.space_id, str)

    def test_space_id_str_kept_as_str(self):
        """space_id 传入 str 时保持 str。"""
        c = JimdbModelVersionClient(space_id="15181")
        self.assertEqual(c.space_id, "15181")
        self.assertIsInstance(c.space_id, str)

    def test_get_client_passes_str_space_id_to_sdk(self):
        """回归：_get_client 必须向 SDK 传 str space_id。

        SDK CJimdbClient.__init__ 对 space_id 直接调 .encode()，传 int 会抛
        'int' object has no attribute 'encode'（且客户端惰性创建，错误在首次
        set/get 时才暴露）。
        """
        with mock.patch("xtask.serv_fmk.ctr_serv.jimdb_tools._JimdbSdkClient") as m:
            c = JimdbModelVersionClient(space_id=28531)  # 传 int 也会被转 str
            c._get_client()
        m.assert_called_once_with(
            "28531", JIMDB_PRE_TOKEN, cfs_url=JIMDB_CFS_URL, config_id=0
        )
        # 确保首参为 str（防止回归为 int）
        self.assertIsInstance(m.call_args[0][0], str)

    def test_lazy_connection(self):
        """构造时不创建连接，首次操作才创建。"""
        c = JimdbModelVersionClient()
        self.assertIsNone(c._client)
        mock_sdk = mock.MagicMock()
        mock_sdk.get.return_value = None
        c._client = mock_sdk
        c.get_model_version("k")
        mock_sdk.get.assert_called_once_with("k")

    def test_close_resets_client(self):
        c = JimdbModelVersionClient()
        sdk_mock = mock.MagicMock()
        c._client = sdk_mock
        c.close()
        sdk_mock.close.assert_called_once()
        self.assertIsNone(c._client)

    def test_close_without_client_is_noop(self):
        c = JimdbModelVersionClient()
        c.close()  # 未创建客户端时 close 不报错
        self.assertIsNone(c._client)


if __name__ == "__main__":
    unittest.main()