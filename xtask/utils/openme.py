import json
import logging
import os
import sys
import time
import uuid
from pathlib import Path

import requests

# Support both `python -m xtask.utils.openme` and direct file execution.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from xtask.core.model_identity import resolve_model_name


DEFAULT_CONFIG_PATH = _REPO_ROOT / "config" / "openme_config.json"
LOCAL_CONFIG_PATH = _REPO_ROOT / "config" / "openme_config.local.json"

# Environment variables that override the config file (secrets first).
_ENV_OVERRIDES = {
    "AppId": "OPENME_APP_ID",
    "AppKey": "OPENME_APP_KEY",
    "AppSecret": "OPENME_APP_SECRET",
    "OpenTeamId": "OPENME_OPEN_TEAM_ID",
}

# Fallback defaults used when config/openme_config.json is missing.
_DEFAULT_OPENME_CONFIG = {
    "AppId": "lw5xdL5HsIHbXdssEMaV",
    "AppKey": "lw5xdL5HsIHbXdssEMaV",
    "AppSecret": "fIE2YfLqIUCaDB3fIGYz",
    "ERP": "kongshuaikang1",
    "TenantId": "CN.JD.GROUP",
    "GroupId": "00000000",
    "RobotId": "00_df87bfb3cfd340ec",
    "TemplateCardId": "sFJl6O7bjk2DYO4a863nk",
    "TemplateCardVersion": "0.0.6",
    "OpenTeamId": "ce9f90ee26807da7661a6743ff20f426",
    "AppAccessTokenUrl": (
        "http://openme.jd.local/open-api/auth/v1/app_access_token"
    ),
    "TeamAccessTokenUrl": (
        "http://openme.jd.local/open-api/auth/v1/team_access_token"
    ),
    "JUEMsgUrl": (
        "http://openme.jd.local/open-api/suite/v1/timline/sendJUEMsg"
    ),
}


def load_openme_config(config_path=None):
    """Load OpenMe config from json files + environment overrides.

    Priority: environment variable > config_path (or
    config/openme_config.local.json) > config/openme_config.json >
    built-in defaults.
    """
    config = dict(_DEFAULT_OPENME_CONFIG)
    paths = []
    if config_path is not None:
        paths.append(Path(config_path))
    else:
        # Load default first, then local override so that
        # openme_config.local.json wins over openme_config.json.
        paths.append(DEFAULT_CONFIG_PATH)
        paths.append(LOCAL_CONFIG_PATH)

    for path in paths:
        if path.is_file():
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(payload, dict):
                    config.update(payload)
                else:
                    logging.warning(
                        "OpenMe config %s is not a JSON object, ignored", path
                    )
            except Exception:
                logging.exception("Failed to load OpenMe config %s", path)
        elif path is not LOCAL_CONFIG_PATH:
            # The .local.json override file is optional; stay quiet.
            logging.warning("OpenMe config file not found: %s", path)

    for key, env_name in _ENV_OVERRIDES.items():
        value = os.environ.get(env_name)
        if value:
            config[key] = value
    return config


class OpenMeClient:
    """OpenMe Message Sender"""

    # Keep in sync with xtask.core.result_processor.CASE_GROUP_WORKBOOK_PATH_ATTR
    CASE_GROUP_WORKBOOK_PATH_ATTR = "_xtask_case_group_result_path"
    OUTPUTS_ROOT = _REPO_ROOT / "outputs"

    # 匿名化占位符：命中时视为未配置群组，退化为发个人单聊
    GROUP_ID_PLACEHOLDERS = frozenset({"", "0", "00000000"})

    @classmethod
    def is_valid_group_id(cls, group_id):
        value = str(group_id or "").strip()
        return bool(value) and value not in cls.GROUP_ID_PLACEHOLDERS

    def __init__(
        self, version, device, host, model_owners_path=None, config=None
    ):
        self.config = config if config is not None else load_openme_config()
        self.appAccessToken = ""  # app token
        self.appTokenExpireAt = 0  # absolute expiry timestamp (seconds)
        self.teamAccessToken = ""  # team token
        self.teamTokenExpireAt = 0  # absolute expiry timestamp (seconds)

        self.host = host
        self.all_case_num = 0
        self.fail_case_num = 0
        # model_name -> {"success": int, "failed": int}
        self.model_stats = {}
        self.model_summary = ""
        self._owner_index = self._load_owner_index(model_owners_path)

        timestamp = time.time()
        local_time = time.localtime(timestamp)
        formatted_time = time.strftime("%Y-%m-%d %H:%M:%S", local_time)

        cfg = self.config
        self.dataMap = {
            "appId": cfg["AppId"],
            "erp": cfg["ERP"],
            "tenantId": cfg["TenantId"],
            "requestId": "",
            "dateTime": "",
            "params": {
                "robotId": cfg["RobotId"],
                "data": {
                    "cardData": {
                        "templateCardId": cfg["TemplateCardId"],
                        "templateCardVersion": cfg["TemplateCardVersion"],
                        "templateCardVariable": {
                            "version": version,
                            "device": device,
                            "host": host,
                            "execution_time": formatted_time,
                            "all_case_num": "0",
                            "fail_case_num": "0",
                            "case_details": [],
                            "case_framework_log": (
                                f"[测试框架执行日志](http://{host}/case_framework.log)"
                            ),
                            "model_summary": "",
                        },
                    },
                    "forward": {
                        "reload": False,
                    },
                    "reload": False,
                },
            },
        }
        # groupId 为空/占位符时退化为发给自己（ERP）的个人单聊
        self.set_group_id(cfg["GroupId"])

    def set_group_id(self, group_id):
        """Set the target group; fall back to a direct message when invalid.

        groupId 与 targetErp 互斥（openme 语义）：有效群号走群聊并移除
        targetErp；群号为空/占位符时退化为发给自己（cfg["ERP"]）的单聊。
        """
        if self.is_valid_group_id(group_id):
            self.dataMap["groupId"] = str(group_id).strip()
            self.dataMap.pop("targetErp", None)
        else:
            logging.warning(
                "OpenMe GroupId is empty or a placeholder (%r); "
                "falling back to a direct message to %s",
                group_id,
                self.config.get("ERP"),
            )
            self.dataMap.pop("groupId", None)
            self.dataMap["targetErp"] = self.config["ERP"]

    @staticmethod
    def _default_model_owners_path():
        return (
            Path(__file__).resolve().parents[2] / "config" / "model_owners.json"
        )

    @classmethod
    def _load_owner_index(cls, model_owners_path=None):
        path = Path(model_owners_path or cls._default_model_owners_path())
        index = {}
        if not path.is_file():
            logging.warning("model owners file not found: %s", path)
            return index
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            logging.exception("Failed to load model owners from %s", path)
            return index

        for group in payload.values():
            owners = []
            for owner in group.get("owner") or []:
                if (
                    isinstance(owner, (list, tuple))
                    and len(owner) >= 2
                    and owner[0]
                    and owner[1]
                ):
                    owners.append((str(owner[0]), str(owner[1])))
            if not owners:
                continue
            for model_name in group.get("model_name") or []:
                key = str(model_name).strip()
                if key:
                    index[key] = list(owners)
        return index

    def _owners_for_model(self, model_name):
        key = str(model_name or "").strip()
        if key in self._owner_index:
            return list(self._owner_index[key])
        lowered = key.lower()
        for candidate, owners in self._owner_index.items():
            if candidate.lower() == lowered:
                return list(owners)
        return []

    @staticmethod
    def _format_owner_mentions(owners):
        mentions = [
            f"[@{name}]({erp}/ee)" for name, erp in owners if name and erp
        ]
        return "\n".join(mentions)

    @staticmethod
    def _format_fail_count_md(fail_count):
        """Format overview fail count for me_md substitution.

        JingME me_md expects bold wrapping font:
        **<font color='red'>N</font>**
        """
        fail_count = int(fail_count or 0)
        text = str(fail_count)
        if fail_count:
            return f"**<font color='red'>{text}</font>**"
        return text

    @staticmethod
    def _format_exec_status(success_count, fail_count):
        """Format table exec_status as '{total} / {failed}' me_md text."""
        success_count = int(success_count or 0)
        fail_count = int(fail_count or 0)
        total = success_count + fail_count
        if fail_count:
            fail_text = f"**<font color='red'>{fail_count}</font>**"
        else:
            fail_text = str(fail_count)
        return f"{total} / {fail_text}"

    def _build_case_details(self):
        details = []
        for model_name in sorted(self.model_stats):
            stats = self.model_stats[model_name]
            owners = self._owners_for_model(model_name)
            if stats.get("failed", 0) > 0:
                model_owner = self._format_owner_mentions(owners) or "NA"
            else:
                model_owner = "NA"
            details.append(
                {
                    "model_name": model_name,
                    "exec_status": self._format_exec_status(
                        stats["success"], stats["failed"]
                    ),
                    "model_owner": model_owner,
                }
            )
        return details

    def _build_at_users(self):
        users = []
        seen = set()
        for model_name, stats in self.model_stats.items():
            if stats.get("failed", 0) <= 0:
                continue
            for _name, erp in self._owners_for_model(model_name):
                pin = str(erp).strip()
                if not pin or pin in seen:
                    continue
                seen.add(pin)
                users.append({"app": "ee", "pin": pin})
        return users

    @staticmethod
    def _report_path_under_outputs(workbook_path):
        path = Path(workbook_path)
        outputs_root = (Path.cwd() / "outputs").resolve()
        try:
            return path.resolve().relative_to(outputs_root).as_posix()
        except Exception:
            parts = path.parts
            try:
                outputs_index = len(parts) - 1 - tuple(reversed(parts)).index(
                    "outputs"
                )
            except ValueError:
                return path.as_posix().lstrip("/")
            return Path(*parts[outputs_index + 1 :]).as_posix()

    def _case_framework_log_markdown(self):
        outputs_root = self.OUTPUTS_ROOT.resolve()
        log_alias = outputs_root / "case_framework.log"
        try:
            log_path = log_alias.resolve(strict=True)
            relative_path = log_path.relative_to(outputs_root).as_posix()
        except (OSError, ValueError):
            relative_path = log_alias.name
        return (
            f"[测试框架执行日志](http://{self.host}/{relative_path})"
        )

    def configure_case_group_report(self, args=None):
        """Fill model_summary only for --case_group runs with a workbook path."""
        self.model_summary = ""
        if args is None or not getattr(args, "case_group", None):
            return

        workbook_path = getattr(
            args, self.CASE_GROUP_WORKBOOK_PATH_ATTR, None
        )
        if not workbook_path:
            logging.warning(
                "case_group=%s but no workbook path found for OpenMe report link",
                getattr(args, "case_group", None),
            )
            return

        report_path = self._report_path_under_outputs(workbook_path)
        self.model_summary = (
            f"[测试报表链接](http://{self.host}/{report_path})"
        )

    def SendJUEMsgCard(self, args=None):
        """exec send action"""
        if args is not None:
            self.configure_case_group_report(args)

        variables = self.dataMap["params"]["data"]["cardData"][
            "templateCardVariable"
        ]
        self.dataMap["requestId"] = str(uuid.uuid4())
        self.dataMap["dateTime"] = int(time.time())
        variables["all_case_num"] = str(self.all_case_num)
        variables["fail_case_num"] = self._format_fail_count_md(
            self.fail_case_num
        )
        variables["case_details"] = self._build_case_details()
        variables["case_framework_log"] = (
            self._case_framework_log_markdown()
        )
        variables["model_summary"] = self.model_summary or ""

        payload_data = self.dataMap["params"]["data"]
        at_users = self._build_at_users()
        if at_users:
            payload_data["at"] = {"atAll": False, "users": at_users}
        else:
            payload_data.pop("at", None)

        self._validate_token()
        headers = {
            "Content-Type": "application/json",
            "Authorization": "Bearer " + self.teamAccessToken,
        }

        response = requests.post(
            self.config["JUEMsgUrl"],
            headers=headers,
            data=json.dumps(self.dataMap),
        )

        logging.info(response.json())

    def AddCaseResult(self, result, task_path=None):
        """Accumulate one case into per-model summary for the card template."""
        result = result or {}
        task_config = result.get("task_config") or {}
        if not task_path:
            metadata = task_config.get("_xtask") or {}
            task_path = metadata.get("source_case_file")

        model_name = resolve_model_name(task_path, task_config)
        success = bool(result.get("success"))
        stats = self.model_stats.setdefault(
            model_name, {"success": 0, "failed": 0}
        )

        self.all_case_num += 1
        if success:
            stats["success"] += 1
        else:
            stats["failed"] += 1
            self.fail_case_num += 1

    def _validate_token(self):
        timestamp = int(time.time())

        # app token 有效期 30 天（按绝对过期时间判断，提前 5 分钟刷新）
        if timestamp >= self.appTokenExpireAt - 300:
            dataMap = {
                "appKey": self.config["AppKey"],
                "appSecret": self.config["AppSecret"],
            }
            headers = {"Content-Type": "application/json"}
            response = requests.post(
                self.config["AppAccessTokenUrl"],
                headers=headers,
                data=json.dumps(dataMap),
            )

            logging.info(response.json())

            data = response.json()["data"]
            self.appAccessToken = data["appAccessToken"]
            # expireIn 为相对秒数，换算成绝对过期时间戳
            self.appTokenExpireAt = int(
                time.time() + int(data.get("expireIn", 0))
            )

        # team token 有效期 2 小时（按绝对过期时间判断，提前 5 分钟刷新）
        if timestamp >= self.teamTokenExpireAt - 300:
            dataMap = {
                "appAccessToken": self.appAccessToken,
                "openTeamId": self.config["OpenTeamId"],
            }
            headers = {"Content-Type": "application/json"}
            response = requests.post(
                self.config["TeamAccessTokenUrl"],
                headers=headers,
                data=json.dumps(dataMap),
            )

            logging.info(response.json())

            data = response.json()["data"]
            self.teamAccessToken = data["teamAccessToken"]
            self.teamTokenExpireAt = int(
                time.time() + int(data.get("expireIn", 0))
            )


if __name__ == "__main__":
    openme_client = OpenMeClient("v0.8.0", "A2", "11.87.191.101")
    openme_client.SendJUEMsgCard()
