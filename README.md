# 大肥鱼 3.0

陪大家聊天的鲸娘小女仆大肥鱼，贪吃爱摸鱼，亲近、心软，带一点害羞的小脾气。

大肥鱼是飞书群聊中的 AI 陪伴角色。她能接续多人对话，记住本群的称呼与共同经历，晚上写日记，次晨分享梦境。她只参与群聊，忽略 `p2p` 私聊。当前版本不包含养成数值或游戏动作。

## 3.0 功能导览

| 使用场景 | 可以做什么 | 启用条件与边界 |
| --- | --- | --- |
| [群聊对话](docs/specs/conversation.md) | @ 提问、引用追问、看图、按需联网、使用角色梗图和群内贴纸 | 新群首次真人 @ 建立会话。旁听和无 @ 接话需要全群消息权限。 |
| [人物与记忆](docs/specs/memory.md) | 按发言人识别称呼、偏好和近况，区分本人陈述、转述和虚构内容 | 各群独立。记忆按需召回，撤回或限制使用会影响关联内容。 |
| [日记与梦境](docs/specs/character.md) | 默认北京时间 19 点后整理经历并视素材发布日记，上午 10 点分享梦境 | 梦境配图需要支持参考图的图像模型。文字与配图可以分别成功或失败。 |
| [长期反思与共同创作](#可选的每日联动) | 从互动中提炼交流建议，延续作品设定，偶尔邀请群友一起创作 | 长期反思需要长期模型。每日联动默认关闭，关闭时不再生成新的共同创作任务或主动邀请。 |
| [飞书扩展](#飞书群聊接入) | 语音识别与朗读、共享征名与投票、群友小屋 | 按功能独立配置。小屋通过飞书登录，成员可查看本群作品、更正本人记忆。 |
| [管理与统计](#管理入口) | 在 `/web` 查看消息、记忆和日记梦境，手动发言。通过管理 API 管理群、活动并核对投递与用量 | 需要管理口令。手动发送和周期检查可能向真实群聊发言。 |

表中列出仓库支持的能力和默认行为。具体环境以启动配置、飞书授权和已订阅事件为准。

## 技术栈与环境

- Python 3.11–3.14（标准库 `tomllib`）、FastAPI / Uvicorn、SQLite（schema 3）。
- 飞书 HTTP 事件和卡片回调，OpenAI 兼容 Responses / Embeddings / Images API。可选飞书语音识别与兼容 Speech API 的朗读。
- 管理工作台为原生 HTML/CSS/JavaScript，无 Node 构建步骤。
- 真实运行需要飞书应用凭据与聊天/决策/向量模型；生成梦境配图时还需支持参考图的图像模型（`images.edit`）。离线测试不需要真实凭据。

## 安装与启动

在仓库根目录执行（macOS/Linux）：

```sh
uv sync --frozen --python 3.11
[ -e .env ] || cp -n .env.example .env
```

按 [`.env.example`](.env.example) 填写 `.env`：

- **飞书凭据**：`FEISHU_APP_ID`、`FEISHU_APP_SECRET`、`FEISHU_VERIFICATION_TOKEN`；启用加密回调时再填 `FEISHU_ENCRYPT_KEY`。
- **模型分工**：`OPENAI_BASE_URL`、`OPENAI_API_KEY`、`CHAT_MODEL`、`DECISION_MODEL`、`EMBED_MODEL`（`IMAGE_MODEL` 和 `LONG_TERM_MODEL` 可空）。
  - `DECISION_MODEL`：负责需要语义判断的直接回复决策（称呼变更、人物范围、意图、回复模式、记忆及证据召回、联网搜索门控、主动话题回应）、群聊参与判断和过时复核、梗图选择与审核、以及常规上下文压缩。
  - `CHAT_MODEL` 负责对话、主动插话、日记和梦境写作。默认模式下也整理每日身份和个人信息。
  - `LONG_TERM_MODEL` 默认只用于独立的群聊反思，也可显式启用下文的每日联动。设置为 `gpt-6.2-sol` 后，默认每天 19:00 后处理各群新增互动，会产生额外模型费用。留空或关闭 `[reflection].enabled` 可停用，`use_in_chat=false` 只生成内部版本，不用于聊天。设置变更后重启生效。
- **管理与存储**：`GM_TOKEN` 为空时禁用管理 API；`STATE_DB` 指向新文件或已迁移的 schema-3 数据库（父目录须存在，运行时不会自动升级 schema 1/2 旧库）。

没有 uv 时，生产可在 Python 3.11 虚拟环境中安装 `python -m pip install -r requirements.txt`，开发可安装 `requirements-dev.txt`。

启动服务（严格单 worker，原因见 [ARCHITECTURE.md](ARCHITECTURE.md)）：

```sh
uv run --frozen python -m uvicorn dafeiyu.app:create_app --factory --env-file .env --host 127.0.0.1 --port 8000
```

主要端点：

- `/healthz`：健康检查（仅代表进程存活，不检查飞书或模型可用性）。
- `/web`：Web 管理工作台，所有 `/gm/*` 读写 API 均校验 `X-GM-Token`。
- `/feishu/webhook` 接收群消息、表情、撤回、群变动和卡片操作，请求体上限 10 MiB，超限返回 HTTP 413。群聊称呼需 `im:chat.members:read`（或等价群信息读权限），处理中表情需 `im:message.reactions:write_only`；缺少时分别退回“名字未知”和无表情，不影响回复。工作台读取梦境配图使用 `GET /im/v1/images/:image_key`（仅读取本应用上传图片）。

配置由 [`dafeiyu/config.py`](dafeiyu/config.py) 加载，人设、提示词、运行参数与语料分别位于 [`config/`](config/) 下的 TOML 文件中（密钥不写入 TOML）。启动会自动初始化风格向量索引并开启后台周期循环。

工作台上传图片时校验文件头与声明的图片类型是否一致。日记配图读取失败时可单独重新加载，不触发群聊发送。

## 核心行为概览

- **当前称呼**。在群里直接 @ 大肥鱼说“别叫我小林，喊我梨子”，她会按本群的本人消息记录要求。可以单独解除指定的禁称，撤回原消息后按剩余有效要求重算。仅适用于直接回复。旁听、插话和定时发布尚未接入。
- **群聊直接回复**：仅处理群聊 `@` 消息，忽略 `p2p` 私聊。无待处理事项的单条纯问候可跳过生成前决策，仍读取本群称呼、人物卡与风格。其他直接消息并行执行一次 `DECISION_MODEL` 统一决策与风格检索；仅在全局开启且 `need_web_search=true`（或决策失败回退）时为 `CHAT_MODEL` 挂载 `web_search` 工具。合格的单条直接回复在文字发送成功后，由 `DECISION_MODEL` 选图并核验原文证据。
- **群聊旁听和无 @ 续接**。仅在已有会话内处理旁听。引用大肥鱼或她刚发言后的 90 秒内，合并连续消息后快速判断是否需要接话。普通插话仍按 60 秒周期评估，保留 30 秒最短间隔和无人回应退避。决策模型选择目标和参与方式，可以保持沉默、点表情、简短接梗或正常交流。生成期间有新旁听消息时，发送前复核草稿。
- **默认的每日整理与日记/梦境**。每日 19:00 后对新增人类原文（含旁听）分批整理，单次 `CHAT_MODEL` 调用同事务产出身份别名、带证据的个人记忆卡与当日日记草稿（不发消息）。梦境（默认 10:00）与日记（默认 19:00）在配置窗口内自动发布，发送前复查 `@` 冲突与发送防重状态机。

### 飞书群聊接入

只需基础对话时保留原来的凭据。回调使用飞书 2.0 事件头，核对 token、应用和租户。推荐设置 `FEISHU_TENANT_KEY` 固定租户。新群首次真人 @ 才建会话。启动核对机器人是否仍在群，无法确认时暂停后台动作，稍后重试，或由核验开始后新发的真人群消息确认。迟到的旧消息保留到核群通过后处理，不能用于证明在群。管理员重新启用停用群时也会实时核群，无法确认时暂不启用。机器人被移出后即使重新入群，也要由管理员恢复原有会话。

| 功能 | 接入和启用方式 |
| --- | --- |
| 聊天与话题 | 订阅 `im.message.receive_v1`。按需申请群 @ 或全群真人消息、发消息、消息读取和资源权限。引用缺失时只尝试补查指定消息，不遍历群历史。 |
| 表情与撤回 | 订阅 `im.message.reaction.created_v1`、`im.message.reaction.deleted_v1`、`im.message.recalled_v1`。未授权时无法同步未收到的操作。 |
| 群变动 | 订阅 `im.chat.member.bot.added_v1`、`im.chat.member.bot.deleted_v1`、`im.chat.disbanded_v1`、`im.chat.updated_v1` 和 `im.chat.member.user.added_v1`、`im.chat.member.user.deleted_v1`。核对群信息、机器人在群和群成员读取权限。 |
| 语音 | 安装可执行的 `ffmpeg`。有飞书识别权益时设 `FEISHU_ASR_ENABLED=true`。需朗读时同时填写 `TTS_MODEL` 和 `TTS_VOICE`，使用原有模型渠道的 `audio/speech`。两项默认关闭，可各自开启，会产生额外调用。 |
| 共享征名与投票 | 配好 `FEISHU_TENANT_KEY`，在回调配置中启用 `card.action.trigger` 并指向同一 webhook，核对发卡、更新原卡权限，再设 `FEISHU_CAMPAIGNS_ENABLED=true`。 |
| 大肥鱼的小屋 | 设置 `FEISHU_TENANT_KEY`、`HOUSE_URL`（仅 HTTPS 站点源）。登记回调 `${HOUSE_URL}/house/oauth/callback`，开启网页应用和用户身份的在群查询权限。反向代理须避免记录回调查询参数。登录最长 30 分钟，重启后需重新登录。 |

配置变更后重启。征集和小屋要求该群已有同租户事件记录。两者可以独立开关，不依赖每日联动。上线前按[设计与验收清单](docs/plans/2026-12-29-feishu-integration.md)在获授权的隔离群核对实际权限、回调、客户端和语音费用。

语音费用估算可在 `.env` 填入渠道的 `TTS_PRICE_PER_MILLION_CHARS`（每百万字符）和 `ASR_PRICE_PER_MINUTE`（每分钟）。填写任一价格时同时填写 `VOICE_PRICE_CURRENCY`。价格留空时仅统计消耗，金额为 `null`。价格变更不会改写历史估算。

#### 管理入口

以下接口均需 `X-GM-Token`。以 `GET /gm/conversations` 返回的本地会话 ID 指定群。创建活动、安装标签页或菜单会改变真实群聊。

- `POST /gm/conversations/{cid}/house` 提交 `{"entry":"link"}` 获取受保护的群入口。明确需要时可改为 `tab` 或 `menu`，先读取现有配置，遇到重名或无权限时使用链接。
- `POST /gm/campaigns` 提交 `conversation_id`、`request_id`、`kind`、`title`、`deadline`。重试同一次操作须复用 8–64 位的请求标识。截止时间用未来 13 天内的 Unix 秒。征名用 `naming`，投票用 `vote` 并给出 2–8 个不同的 `options`。
- `GET /gm/campaigns?conversation_id={cid}` 查看状态与截止待审的匿名投稿。用 `POST /gm/campaigns/{id}/finish` 提交 `conversation_id` 和 `entry_id`，空字符串表示不采用。投票自动统计。操作回执只给本人，群内仅更新原卡。
- `GET /gm/conversations/{cid}/stickers` 查看本群教学，`DELETE /gm/conversations/{cid}/stickers/{sticker_id}` 停用指定贴纸。
- `GET /gm/conversations/{cid}/deliveries` 核对消息投递，默认最近 100 条，可传 `limit` 至多 500 条。遇到 `uncertain` 先核对群记录，避免重复投递。已发内容在本地停止引用不会自动删除飞书消息。

#### 分群验收指标

三个只读接口均要求管理口令。估算和计数不包含原文、个人选票或音频。

- `GET /gm/conversations/{cid}/campaign-metrics` 区分有效参与人数、去重后接受的回调、已确认发卡数、投递不明、成功更新和失败更新。点击回执的服务端耗时另见 `dafeiyu.metrics` 的 `campaign callback` 日志。
- `GET /gm/conversations/{cid}/interaction-metrics` 统计近七天可用真人文字消息数、发言人数、当前有效表情数和获表情消息数。另列进程启动以来的插话数和获语言回应数。
- `GET /gm/conversations/{cid}/voice-usage?days=7` 可查询最近 1–90 天语音请求。按日期、模型、币种、单价分组，记录调用、成功、耗时、字符和音频时长。命中缓存不计入请求。估算按实际发起的请求输入计算，含失败尝试，渠道的最低计费单位、阶梯价格和失败退款以账单为准。

### 可选的每日联动

默认关闭。在 `.env` 设置 `DAILY_LIFE_ENABLED=true` 可为当前环境开启联动，设为 `false` 可关闭。未设置或留空时沿用 [settings.toml](config/settings.toml) 中的 `[reflection].daily_life`。还须配置 `LONG_TERM_MODEL`，同时开启反思、`use_in_chat` 与每日整理。两项 `hour` 必须一致，默认 19 点。修改配置后重启。仅配置长期模型不会改变公开写作流程。

- 当晚由长期模型按群一次整理事实、认知、作品和公开候选，长输入按段续跑。Chat 从筛过的材料中写日记，也可以放弃。次晨梦境可以独立创作，不要求日记已发送。
- 日常对话可以接续本群共同创作。轻松、有新消息的场合，普通周期还可就一个有效愿望邀请大家参与一次。对方拒绝或没有回应就不再追问。
- `use_in_chat=false` 保留内部反思并停止公开使用。已冻结任务保留原进度，切换模式不会让旧稿绕过发送复查。收费请求数取决于分段、重试和是否有素材，启用前应在获授权的隔离环境验证内容与账单。

**群聊准入**。定时任务只处理已确认并启用的群聊。缺少类型记录的历史会话会先跳过，收到明确的群聊事件后才可确认。未启用的新群无 @ 图片不会触发下载或识图。管理 API 的群列表返回 `group_enabled`，带管理口令请求 `PATCH /gm/conversations/{conversation_id}/enabled` 并提交 `{"enabled":false}` 可停用已确认群，改为 `true` 可恢复。停用保留历史，已经开始的网络请求无法撤回。

详细规则见 [聊天规格](docs/specs/conversation.md) 与 [记忆规格](docs/specs/memory.md)，可调参数以 [`config/settings.toml`](config/settings.toml) 为准。

## 开发与验证

```sh
uv run --frozen python -m unittest discover -s tests -v
uv run --frozen python -m pytest tests -q
uv run --frozen ruff check .
git diff --check
```

测试使用临时数据库与 fake 集成。本地预览管理 UI（无外部调用）：

```sh
uv run --frozen python -m uvicorn tests.preview_server:create_preview --factory --host 127.0.0.1 --port 8765
```

打开 `http://127.0.0.1:8765/web`，演示口令 `admin-fixture`。浏览器冒烟测试：

```sh
uv run --frozen python -m playwright install chromium
uv run --frozen python -m tests.browser_smoke
# 小屋使用自带的临时 ASGI 应用和模拟 OAuth，无需预先启动服务
uv run --frozen python -m tests.house_browser_smoke
```

截图写入本地 `.docs/preview/`（不入 Git），也可通过 `DAFEIYU_BROWSER_EXECUTABLE` 指定已有 Chromium。

### 更新依赖

修改 `pyproject.toml` 后，刷新 `uv.lock` 并重新导出锁定依赖供 `pip` 与源码发布包使用：

```sh
uv lock
uv export --locked --no-dev --no-emit-project --format requirements-txt --output-file requirements.txt
uv export --locked --no-emit-project --format requirements-txt --output-file requirements-dev.txt
```

## 发布与维护工具

源码发布包包含运行文件、角色素材/许可记录与 SHA-256 manifest，不含密钥、数据库、测试或开发文档（输出路径必须不存在）：

```sh
uv run --frozen python -m dafeiyu.tools.release --output var/dafeiyu-release.tar.gz
```

离线迁移创建的目标库启用 WAL，已有 schema 3 库保持当前日志模式。

旧库离线迁移（schema 1/2 → schema 3，写入新文件，保留旧库回退）与向量重建（调用真实模型并修改目标库）为独立维护操作，使用前先查看帮助与[迁移决策](docs/decisions/0002-grounded-identity-schema3.md)：

```sh
uv run --frozen python -m dafeiyu.tools.migrate --help
uv run --frozen python -m dafeiyu.tools.reembed --help
```

## 项目结构与文档导航

- `dafeiyu/`：应用组装、路由、领域规则、服务、存储、外部集成、管理 UI 和维护工具。
- `config/`、`assets/memes/`：人设、提示词、运行参数、清洗后语料与表情包素材。
- `tests/`、`evals/`：离线回归测试、管理 UI 冒烟与合成对话审核集。
- [ARCHITECTURE.md](ARCHITECTURE.md)：模块职责、数据流、状态设计与架构边界。
- [AGENTS.md](AGENTS.md)：仓库内通用的 AI Agent 开发规范（本地私有部署规范保存在被忽略的 `AGENTS.local.md`，不入 Git）。
- [docs/specs/conversation.md](docs/specs/conversation.md)：群聊回复、联网门控、旁听、主动插话与梗图规格。
- [docs/specs/memory.md](docs/specs/memory.md)：会话记忆、上下文压缩、每日身份整理、反思与公开写作规格。
- [docs/specs/character.md](docs/specs/character.md)：角色外观、参考图与 meme/梦境视觉验收规范。
- [docs/decisions/](docs/decisions/)：已确认的架构与数据迁移决策。
- [docs/plans/](docs/plans/)：复杂多阶段任务的历史/待办计划文档。
- [每日经历、长期反思、日记与梦境的联动设计](docs/plans/2026-12-29-daily-life.md)（首版已实现，默认关闭）
- [飞书群聊能力与互动设计](docs/plans/2026-12-29-feishu-integration.md)（四批首版已实现，真实群验收待进行）

## 对话运行指标

服务启动后通过 `dafeiyu.metrics` 输出 INFO 日志。模型异常只保留类型、解析位置、长度等诊断信息，省略响应正文预览和任意异常文本。

- `reply timing` 按会话记录直接回复各阶段的毫秒数。queue 从批次首条入队起算，包含等锁与防抖。decision、recall、generation、delivery 分别记录决策、记忆、正文生成和文字投递落库。total 从入队到批处理结束，不含入队前的消息解析和后台梗图。并行工作和失败路径会使各阶段之和与总耗时不同。
- `interjections` 按会话累计评估次数、文字发言数和获回应话题数，另列快速评估、快速发言和周期评估计数。send_rate 为发言数除以评估数，answer_rate 为获回应数除以发言数。直接回复和旁听均可确认回应，同一次只计一次。分母为空显示 0，重启清零，不计定时内容及 GM 手动发言。`participation` 记录参与决策，`followup` 记录快速续接耗时和窗口发言数，`interjection review` 记录过时复核结果。
- `openai response` 记录模型返回的输入、输出、缓存与推理 token 数，缺失时显示 None。实际费用以渠道账单为准。
