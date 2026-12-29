# 大肥鱼 2.0

陪大家聊天的鲸娘小女仆大肥鱼，贪吃爱摸鱼，亲近、心软，带一点害羞的小脾气。

飞书群聊机器人：支持群聊 `@` 直接回复、群聊旁听、快速续接与周期插话、分会话记忆与身份档案、定时梦境/日记，以及 Web 管理工作台（忽略私聊 `p2p` 消息）。当前版本是纯对话应用，不再包含养成数值或游戏动作。

## 技术栈与环境

- Python 3.11–3.14（标准库 `tomllib`）、FastAPI / Uvicorn、SQLite（schema 3）。
- 飞书 HTTP 事件回调（`im.message.receive_v1`）；模型统一使用 OpenAI 兼容 Responses / Embeddings / Images API。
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
  - `DECISION_MODEL`：负责每轮直接回复的统一决策（人物范围、意图、回复模式、记忆检索、联网搜索门控、主动话题回应）、群聊参与判断和过时复核、梗图选择与审核、以及常规上下文压缩。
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
- `/feishu/webhook`：飞书 `im.message.receive_v1` 回调入口，请求体上限 10 MiB，超限返回 HTTP 413。群聊称呼需 `im:chat.members:read`（或等价群信息读权限），处理中表情需 `im:message.reactions:write_only`；缺少时分别退回“名字未知”和无表情，不影响回复。工作台读取梦境配图使用 `GET /im/v1/images/:image_key`（仅读取本应用上传图片）。

配置由 [`dafeiyu/config.py`](dafeiyu/config.py) 加载，人设、提示词、运行参数与语料分别位于 [`config/`](config/) 下的 TOML 文件中（密钥不写入 TOML）。启动会自动初始化风格向量索引并开启后台周期循环。

工作台上传图片时校验文件头与声明的图片类型是否一致。日记配图读取失败时可单独重新加载，不触发群聊发送。

## 核心行为概览

- **群聊直接回复**：仅处理群聊 `@` 消息，忽略 `p2p` 私聊。每批直接消息并行执行一次 `DECISION_MODEL` 统一决策与风格检索；仅在全局开启且 `need_web_search=true`（或决策失败回退）时为 `CHAT_MODEL` 挂载 `web_search` 工具。合格的单条直接回复在文字发送成功后，由 `DECISION_MODEL` 选图并核验原文证据。
- **群聊旁听和无 @ 续接**。仅在已有会话内处理旁听。引用大肥鱼或她刚发言后的 90 秒内，合并连续消息后快速判断是否需要接话。普通插话仍按 60 秒周期评估，保留 30 秒最短间隔和无人回应退避。决策模型选择目标和参与方式，可以保持沉默、点表情、简短接梗或正常交流。生成期间有新旁听消息时，发送前复核草稿。
- **默认的每日整理与日记/梦境**。每日 19:00 后对新增人类原文（含旁听）分批整理，单次 `CHAT_MODEL` 调用同事务产出身份别名、带证据的个人记忆卡与当日日记草稿（不发消息）。梦境（默认 10:00）与日记（默认 19:00）在配置窗口内自动发布，发送前复查 `@` 冲突与发送防重状态机。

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

## 对话运行指标

服务启动后通过 `dafeiyu.metrics` 输出 INFO 日志。模型异常只保留类型、解析位置、长度等诊断信息，省略响应正文预览和任意异常文本。

- `reply timing` 按会话记录直接回复各阶段的毫秒数。queue 从批次首条入队起算，包含等锁与防抖。decision、recall、generation、delivery 分别记录决策、记忆、正文生成和文字投递落库。total 从入队到批处理结束，不含入队前的消息解析和后台梗图。并行工作和失败路径会使各阶段之和与总耗时不同。
- `interjections` 按会话累计评估次数、文字发言数和获回应话题数，另列快速评估、快速发言和周期评估计数。send_rate 为发言数除以评估数，answer_rate 为获回应数除以发言数。直接回复和旁听均可确认回应，同一次只计一次。分母为空显示 0，重启清零，不计定时内容及 GM 手动发言。`participation` 记录参与决策，`followup` 记录快速续接耗时和窗口发言数，`interjection review` 记录过时复核结果。
- `openai response` 记录模型返回的输入、输出、缓存与推理 token 数，缺失时显示 None。实际费用以渠道账单为准。
