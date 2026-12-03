import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from xtask.utils.openme import OpenMeClient, load_openme_config


class OpenMeClientStatsTest(unittest.TestCase):
    def setUp(self):
        owners = {
            "glm": {
                "owner": [
                    ["沈运恒", "shenyunheng3"],
                    ["沈效龙", "ext.shenxiaolong5"],
                ],
                "model_name": ["glm_5", "glm_4.7"],
            },
            "Qwen3": {
                "owner": [["冯艳", "fengyan.119"]],
                "model_name": ["qwen3_8b"],
            },
        }
        self._tmpdir = tempfile.TemporaryDirectory()
        self.owners_path = Path(self._tmpdir.name) / "model_owners.json"
        self.owners_path.write_text(
            json.dumps(owners), encoding="utf-8"
        )
        self.client = OpenMeClient(
            "main",
            "A3-ARM",
            "10.0.0.1",
            model_owners_path=self.owners_path,
        )

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_add_case_result_aggregates_by_yaml_parent_model(self):
        glm_yaml = Path(self._tmpdir.name) / "glm_5" / "case_a.yaml"
        glm_yaml.parent.mkdir(parents=True)
        glm_yaml.write_text("case_name: a\n", encoding="utf-8")
        qwen_yaml = Path(self._tmpdir.name) / "qwen3_8b" / "case_b.yaml"
        qwen_yaml.parent.mkdir(parents=True)
        qwen_yaml.write_text("case_name: b\n", encoding="utf-8")

        self.client.AddCaseResult(
            {"success": True, "task_config": {"case_name": "a"}},
            task_path=str(glm_yaml),
        )
        self.client.AddCaseResult(
            {"success": False, "task_config": {"case_name": "a2"}},
            task_path=str(glm_yaml),
        )
        self.client.AddCaseResult(
            {"success": True, "task_config": {"case_name": "b"}},
            task_path=str(qwen_yaml),
        )

        self.assertEqual(self.client.all_case_num, 3)
        self.assertEqual(self.client.fail_case_num, 1)
        self.assertEqual(
            self.client.model_stats,
            {
                "glm_5": {"success": 1, "failed": 1},
                "qwen3_8b": {"success": 1, "failed": 0},
            },
        )

    def test_send_builds_template_rows_and_ats_failed_owners(self):
        self.client.model_stats = {
            "glm_5": {"success": 2, "failed": 1},
            "qwen3_8b": {"success": 3, "failed": 0},
        }
        self.client.all_case_num = 6
        self.client.fail_case_num = 1
        self.client.teamAccessToken = "token"
        self.client.appTokenExpireAt = int(1e12)
        self.client.teamTokenExpireAt = int(1e12)

        with mock.patch.object(
            OpenMeClient, "_validate_token"
        ), mock.patch("xtask.utils.openme.requests.post") as post:
            post.return_value.json.return_value = {"code": 0}
            self.client.SendJUEMsgCard()

        payload = json.loads(post.call_args.kwargs["data"])
        variables = payload["params"]["data"]["cardData"]["templateCardVariable"]
        self.assertEqual(variables["all_case_num"], "6")
        self.assertEqual(
            variables["fail_case_num"], "**<font color='red'>1</font>**"
        )
        self.assertEqual(
            variables["case_details"],
            [
                {
                    "model_name": "glm_5",
                    "exec_status": "3 / **<font color='red'>1</font>**",
                    "model_owner": (
                        "[@沈运恒](shenyunheng3/ee)\n"
                        "[@沈效龙](ext.shenxiaolong5/ee)"
                    ),
                },
                {
                    "model_name": "qwen3_8b",
                    "exec_status": "3 / 0",
                    "model_owner": "NA",
                },
            ],
        )
        self.assertEqual(
            payload["params"]["data"]["at"],
            {
                "atAll": False,
                "users": [
                    {"app": "ee", "pin": "shenyunheng3"},
                    {"app": "ee", "pin": "ext.shenxiaolong5"},
                ],
            },
        )

    def test_send_uses_timestamped_case_framework_log_target(self):
        outputs_root = Path(self._tmpdir.name) / "outputs"
        log_dir = outputs_root / "log"
        log_dir.mkdir(parents=True)
        timestamped_log = log_dir / "case_framework_20260811_180035.log"
        timestamped_log.write_text("framework log\n", encoding="utf-8")
        (outputs_root / "case_framework.log").symlink_to(
            Path("log") / timestamped_log.name
        )
        self.client.teamAccessToken = "token"
        self.client.appTokenExpireAt = int(1e12)
        self.client.teamTokenExpireAt = int(1e12)

        with mock.patch.object(
            OpenMeClient, "OUTPUTS_ROOT", outputs_root
        ), mock.patch.object(
            OpenMeClient, "_validate_token"
        ), mock.patch("xtask.utils.openme.requests.post") as post:
            post.return_value.json.return_value = {"code": 0}
            self.client.SendJUEMsgCard()

        payload = json.loads(post.call_args.kwargs["data"])
        variables = payload["params"]["data"]["cardData"][
            "templateCardVariable"
        ]
        self.assertEqual(
            variables["case_framework_log"],
            (
                "[测试框架执行日志](http://10.0.0.1/log/"
                "case_framework_20260811_180035.log)"
            ),
        )

    def test_case_framework_log_falls_back_when_alias_is_missing(self):
        outputs_root = Path(self._tmpdir.name) / "missing_outputs"
        with mock.patch.object(
            OpenMeClient, "OUTPUTS_ROOT", outputs_root
        ):
            link = self.client._case_framework_log_markdown()

        self.assertEqual(
            link,
            "[测试框架执行日志](http://10.0.0.1/case_framework.log)",
        )

    def test_case_framework_log_falls_back_for_external_target(self):
        outputs_root = Path(self._tmpdir.name) / "outputs_external"
        outputs_root.mkdir()
        external_log = Path(self._tmpdir.name) / "external.log"
        external_log.write_text("external\n", encoding="utf-8")
        (outputs_root / "case_framework.log").symlink_to(external_log)

        with mock.patch.object(
            OpenMeClient, "OUTPUTS_ROOT", outputs_root
        ):
            link = self.client._case_framework_log_markdown()

        self.assertEqual(
            link,
            "[测试框架执行日志](http://10.0.0.1/case_framework.log)",
        )

    def test_send_omits_at_when_no_failures(self):
        self.client.model_stats = {
            "qwen3_8b": {"success": 2, "failed": 0},
        }
        self.client.all_case_num = 2
        self.client.fail_case_num = 0
        self.client.teamAccessToken = "token"
        self.client.appTokenExpireAt = int(1e12)
        self.client.teamTokenExpireAt = int(1e12)

        with mock.patch.object(
            OpenMeClient, "_validate_token"
        ), mock.patch("xtask.utils.openme.requests.post") as post:
            post.return_value.json.return_value = {"code": 0}
            self.client.SendJUEMsgCard()

        payload = json.loads(post.call_args.kwargs["data"])
        self.assertNotIn("at", payload["params"]["data"])
        variables = payload["params"]["data"]["cardData"]["templateCardVariable"]
        self.assertEqual(variables["fail_case_num"], "0")
        self.assertEqual(variables["model_summary"], "")

    def test_send_payload_uses_direct_message_without_group(self):
        """占位符群号下实际发送的 payload 不含 groupId。"""
        self.client.set_group_id("00000000")
        self.client.teamAccessToken = "token"
        self.client.appTokenExpireAt = int(1e12)
        self.client.teamTokenExpireAt = int(1e12)

        with mock.patch.object(
            OpenMeClient, "_validate_token"
        ), mock.patch("xtask.utils.openme.requests.post") as post:
            post.return_value.json.return_value = {"code": 0}
            self.client.SendJUEMsgCard()

        payload = json.loads(post.call_args.kwargs["data"])
        self.assertNotIn("groupId", payload)
        self.assertEqual(payload["targetErp"], self.client.config["ERP"])

    def test_send_sets_model_summary_for_case_group_workbook(self):
        workbook = (
            Path.cwd()
            / "outputs"
            / "daily_group"
            / "daily_group_20260811_101112.xlsx"
        )
        args = SimpleNamespace(
            case_group="daily_group",
            **{
                OpenMeClient.CASE_GROUP_WORKBOOK_PATH_ATTR: str(workbook),
            },
        )
        self.client.teamAccessToken = "token"
        self.client.appTokenExpireAt = int(1e12)
        self.client.teamTokenExpireAt = int(1e12)

        with mock.patch.object(
            OpenMeClient, "_validate_token"
        ), mock.patch("xtask.utils.openme.requests.post") as post:
            post.return_value.json.return_value = {"code": 0}
            self.client.SendJUEMsgCard(args=args)

        payload = json.loads(post.call_args.kwargs["data"])
        self.assertEqual(
            payload["params"]["data"]["cardData"]["templateCardVariable"][
                "model_summary"
            ],
            (
                "[测试报表链接](http://10.0.0.1/"
                "daily_group/daily_group_20260811_101112.xlsx)"
            ),
        )

    def test_send_skips_model_summary_without_case_group(self):
        args = SimpleNamespace(case_group=None)
        self.client.teamAccessToken = "token"
        self.client.appTokenExpireAt = int(1e12)
        self.client.teamTokenExpireAt = int(1e12)

        with mock.patch.object(
            OpenMeClient, "_validate_token"
        ), mock.patch("xtask.utils.openme.requests.post") as post:
            post.return_value.json.return_value = {"code": 0}
            self.client.SendJUEMsgCard(args=args)

        payload = json.loads(post.call_args.kwargs["data"])
        self.assertEqual(
            payload["params"]["data"]["cardData"]["templateCardVariable"][
                "model_summary"
            ],
            "",
        )


class LoadOpenMeConfigTest(unittest.TestCase):
    """Tests for config file loading and env-var secret overrides."""

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmpdir.cleanup)
        self.config_path = Path(self._tmpdir.name) / "openme_config.json"

    def test_loads_values_from_config_file(self):
        self.config_path.write_text(
            json.dumps({"GroupId": "group-1", "ERP": "erp1"}),
            encoding="utf-8",
        )
        config = load_openme_config(config_path=self.config_path)
        self.assertEqual(config["GroupId"], "group-1")
        self.assertEqual(config["ERP"], "erp1")
        # Non-overridden keys fall back to defaults.
        self.assertTrue(config["AppId"])

    def test_env_vars_override_secret_fields(self):
        self.config_path.write_text(
            json.dumps({"AppSecret": "secret-from-file"}), encoding="utf-8"
        )
        env = {
            "OPENME_APP_SECRET": "secret-from-env",
            "OPENME_APP_KEY": "key-from-env",
        }
        with mock.patch.dict("os.environ", env, clear=False):
            config = load_openme_config(config_path=self.config_path)
        self.assertEqual(config["AppSecret"], "secret-from-env")
        self.assertEqual(config["AppKey"], "key-from-env")

    def test_local_config_overrides_default_config(self):
        default_path = Path(self._tmpdir.name) / "openme_config.json"
        local_path = Path(self._tmpdir.name) / "openme_config.local.json"
        default_path.write_text(
            json.dumps(
                {"TemplateCardId": "default-card", "GroupId": "group-1"}
            ),
            encoding="utf-8",
        )
        local_path.write_text(
            json.dumps({"TemplateCardId": "local-card"}), encoding="utf-8"
        )
        with mock.patch(
            "xtask.utils.openme.DEFAULT_CONFIG_PATH", default_path
        ), mock.patch(
            "xtask.utils.openme.LOCAL_CONFIG_PATH", local_path
        ):
            config = load_openme_config()
        # local wins on overlap ...
        self.assertEqual(config["TemplateCardId"], "local-card")
        # ... and default still fills the non-overridden keys.
        self.assertEqual(config["GroupId"], "group-1")

    def test_missing_config_path_falls_back_to_defaults(self):
        config = load_openme_config(
            config_path=Path(self._tmpdir.name) / "missing.json"
        )
        self.assertTrue(config["AppId"])
        self.assertTrue(config["JUEMsgUrl"])

    def test_client_uses_custom_config_for_payload(self):
        config = dict(load_openme_config())
        config.update(
            {
                "GroupId": "g-42",
                "RobotId": "robot-42",
                "TemplateCardId": "card-42",
            }
        )
        client = OpenMeClient("main", "A3-ARM", "10.0.0.1", config=config)
        self.assertEqual(client.dataMap["groupId"], "g-42")
        self.assertEqual(client.dataMap["params"]["robotId"], "robot-42")
        self.assertEqual(
            client.dataMap["params"]["data"]["cardData"]["templateCardId"],
            "card-42",
        )

    def test_placeholder_group_id_falls_back_to_direct_message(self):
        """GroupId 为空/占位符时退化为发给自己（ERP）的单聊。"""
        for placeholder in ("", "0", "00000000", None):
            with self.subTest(group_id=placeholder):
                config = dict(load_openme_config())
                config["GroupId"] = placeholder
                client = OpenMeClient(
                    "main", "A3-ARM", "10.0.0.1", config=config
                )
                self.assertNotIn("groupId", client.dataMap)
                self.assertEqual(client.dataMap["targetErp"], config["ERP"])

    def test_set_group_id_switches_between_group_and_direct(self):
        config = dict(load_openme_config())
        config["GroupId"] = "00000000"
        client = OpenMeClient("main", "A3-ARM", "10.0.0.1", config=config)

        # 切回有效群号：恢复群聊并移除 targetErp
        client.set_group_id("g-42")
        self.assertEqual(client.dataMap["groupId"], "g-42")
        self.assertNotIn("targetErp", client.dataMap)

        # 再切回占位符：退化单聊并移除 groupId
        client.set_group_id("00000000")
        self.assertNotIn("groupId", client.dataMap)
        self.assertEqual(client.dataMap["targetErp"], config["ERP"])

    def test_validate_token_uses_config_credentials_and_absolute_expiry(self):
        config = dict(load_openme_config())
        config.update(
            {
                "AppKey": "key-1",
                "AppSecret": "secret-1",
                "OpenTeamId": "team-1",
                "AppAccessTokenUrl": "http://app-token-url",
                "TeamAccessTokenUrl": "http://team-token-url",
            }
        )
        client = OpenMeClient("main", "A3-ARM", "10.0.0.1", config=config)

        with mock.patch(
            "xtask.utils.openme.requests.post"
        ) as post, mock.patch(
            "xtask.utils.openme.time.time", return_value=1000
        ):
            # First call returns expireIn=600 for both tokens.
            post.side_effect = [
                mock.Mock(
                    json=lambda: {
                        "data": {
                            "appAccessToken": "app-token",
                            "expireIn": 600,
                        }
                    }
                ),
                mock.Mock(
                    json=lambda: {
                        "data": {
                            "teamAccessToken": "team-token",
                            "expireIn": 600,
                        }
                    }
                ),
            ]
            client._validate_token()

        # app token request payload uses config credentials
        app_call = post.call_args_list[0]
        self.assertEqual(
            json.loads(app_call.kwargs["data"]),
            {"appKey": "key-1", "appSecret": "secret-1"},
        )
        self.assertEqual(app_call.args[0], "http://app-token-url")
        # team token request payload uses config openTeamId
        team_call = post.call_args_list[1]
        self.assertEqual(
            json.loads(team_call.kwargs["data"]),
            {
                "appAccessToken": "app-token",
                "openTeamId": "team-1",
            },
        )
        self.assertEqual(client.appAccessToken, "app-token")
        self.assertEqual(client.teamAccessToken, "team-token")
        # expireIn converted to absolute expiry timestamp
        self.assertEqual(client.appTokenExpireAt, 1600)
        self.assertEqual(client.teamTokenExpireAt, 1600)

        # Second call with now=1299 (< expiry - 300) must not refresh.
        with mock.patch(
            "xtask.utils.openme.requests.post"
        ) as post2, mock.patch(
            "xtask.utils.openme.time.time", return_value=1299
        ):
            client._validate_token()
        post2.assert_not_called()


if __name__ == "__main__":
    unittest.main()
