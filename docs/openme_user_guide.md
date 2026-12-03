# 京ME 消息卡片推送使用指南

xTask 支持在任务执行完成后向京ME（OpenMe）群推送测试结果卡片，包含
模型通过率、失败用例 owner @提及、框架日志链接和测试报表链接。

## 1. 功能开关

推送默认关闭。运行任务时显式加 `--jdme_notify` 开启：

```bash
python main.py --case_group xxx --host_addr 10.0.0.1 --jdme_notify
```

不加该参数则完全不发送卡片（测试跑完只落本地 outputs）。

## 2. CLI 参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--jdme_notify` | 关闭 | 显式开启推送 |
| `--jdme_version` | `main` | 卡片上的版本标签（如 `v0.8.0`） |
| `--jdme_device` | `A3-ARM` | 卡片上的设备标签（如 `A2`） |
| `--jdme_group_id` | 取配置文件 | 临时覆盖发送群 ID |
| `--jdme_robot_id` | 取配置文件 | 临时覆盖机器人 ID |

示例——发到指定群并自定义版本标签：

```bash
python main.py --case_group nightly \
    --host_addr 11.87.191.101 \
    --jdme_notify \
    --jdme_version v0.8.0 \
    --jdme_device A2 \
    --jdme_group_id 00000000
```

## 3. 配置文件

### 3.1 配置优先级

```
环境变量 > config/openme_config.local.json > config/openme_config.json > 内置默认值
```

- `config/openme_config.json`：主配置，随仓库提交，存放群 ID、机器人 ID、
  卡片模板 ID、OpenMe 接口 URL 等非敏感信息。
- `config/openme_config.local.json`：本地覆盖配置，已被 `.gitignore` 排除，
  适合个人或临时环境覆盖（如换群测试），不会误提交。

### 3.2 配置项说明

| 字段 | 说明 |
| --- | --- |
| `AppId` | OpenMe 应用 ID |
| `AppKey` / `AppSecret` | 获取 app access token 的凭证 |
| `ERP` | 消息发送人 ERP |
| `TenantId` | 租户，国内为 `CN.JD.GROUP` |
| `GroupId` | 发送目标京ME群 ID；为空或占位符（如 `00000000`）时自动退化为发给自己（`ERP` 字段）的个人单聊，不再报 `群组不存在` 错误 |
| `RobotId` | 群机器人 ID |
| `TemplateCardId` / `TemplateCardVersion` | 卡片模板 ID 与版本 |
| `OpenTeamId` | 获取 team access token 的团队 ID |
| `AppAccessTokenUrl` / `TeamAccessTokenUrl` / `JUEMsgUrl` | OpenMe 接口地址 |

### 3.3 环境变量（推荐用于 secret）

以下环境变量优先级最高，适合 CI 或不愿把 secret 写盘的场景：

| 环境变量 | 覆盖字段 |
| --- | --- |
| `OPENME_APP_ID` | `AppId` |
| `OPENME_APP_KEY` | `AppKey` |
| `OPENME_APP_SECRET` | `AppSecret` |
| `OPENME_OPEN_TEAM_ID` | `OpenTeamId` |

示例：

```bash
export OPENME_APP_SECRET=xxxx
python main.py --case_group nightly --jdme_notify
```

## 4. 卡片内容

卡片变量在 `config/openme_template.json` 中定义，推送时由
`xtask/utils/openme.py` 填充：

- `version` / `device` / `host`：来自 `--jdme_version` / `--jdme_device` /
  `--host_addr`
- `execution_time`：推送时刻
- `all_case_num` / `fail_case_num`：用例总数与失败数（失败数红色高亮）
- `case_details`：每个模型的 `执行数/失败数` 表格；失败模型的 owner 会被
  @提及（owner 映射来自 `config/model_owners.json`）
- `case_framework_log`：框架执行日志链接（`outputs/case_framework.log`
  符号链接指向的时间戳日志）
- `model_summary`：`--case_group` 运行时附测试报表（xlsx）链接

## 5. 推送链路

```
main.run_validated_workflow()
  ├── OpenMeClient(version, device, host)     # 读配置构造
  ├── run_task_workflow()                     # 每用例结束 AddCaseResult() 累计
  └── --jdme_notify 开启时
        └── SendJUEMsgCard(args)
              ├── configure_case_group_report()  # case_group 报表链接
              ├── _build_case_details() / _build_at_users()
              ├── _validate_token()             # app/team token 刷新
              └── POST openme sendJUEMsg 接口
```

TPE 参数搜索（`run_tpe_parameter_search`）同样通过 `AddCaseResult`
累计结果，但当前搜索流程结束不发送卡片。

## 6. Token 刷新机制

`_validate_token` 维护两类 token：

- **app access token**：有效期约 30 天
- **team access token**：有效期约 2 小时

token 过期时间按绝对时间戳（当前时间 + 接口返回的 `expireIn` 秒数）计算，
提前 300 秒刷新；未到期时直接复用，不发认证请求。

## 7. 常见问题

**Q: 推送没收到？**
1. 确认命令带了 `--jdme_notify`；
2. 确认 `--host_addr` 可被群成员访问（日志/报表链接基于该地址拼接）；
3. 查看日志中 `sendJUEMsg` 响应（`logging.info` 打印返回 JSON）。

**Q: 想换群/换机器人？**
- 临时：`--jdme_group_id` / `--jdme_robot_id`；
- 持久：改 `config/openme_config.json`（或写 `openme_config.local.json` 本地覆盖）。

**Q: 没有可用的群，只想发给自己？**
- 把 `GroupId` 留空或写占位符（如 `00000000`）即可，推送会自动退化为发给自己（`ERP` 字段对应的个人单聊），无需额外配置。

**Q: 单测怎么跑？**

```bash
python -m pytest tests/unit_test/test_openme.py tests/unit_test/test_main.py -q
```

覆盖配置加载优先级、环境变量覆盖、token 过期判断、卡片变量填充等。