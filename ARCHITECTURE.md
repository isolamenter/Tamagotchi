# 架构

大肥鱼是一个单进程异步 Python 服务。HTTP、后台调度和管理 UI 共用 `AppContainer`；SQLite（schema 3）存储会话与记忆，外部副作用集中在飞书和模型集成中。

## 模块与依赖

| 模块 | 职责与边界 |
| --- | --- |
| [`app.py`](dafeiyu/app.py)、[`config.py`](dafeiyu/config.py) | 组合根：读取 `.env`/TOML、创建数据库与服务、注册路由、通过 `lifespan` 管理后台循环与退出清理。导入模块本身不开库。 |
| [`routes/`](dafeiyu/routes/) | 飞书回调、健康检查、管理鉴权/API（`/gm/*`）、静态工作台入口（`/web`）；只调用容器，不承担模型编排。 |
| [`services/`](dafeiyu/services/) | `incoming` 忽略私聊并归一化群聊输入；`reply` 直接回复；`observer` 旁听缓冲落库；`autonomous` 周期 tick 调度与多维打分主动插话；`scheduled` 定时日记/梦境准备与防重状态机；`consolidation` 每日记忆整理与日记草稿；`memory` 上下文压缩与人物定向召回；`style` 风格检索；`delivery` 对外发送与记录。 |
| [`domain/`](dafeiyu/domain/) | 上下文包装、回复解析、状态/时间规则、记忆格式与向量运算、风格与梗图规则；不直接访问飞书或数据库。 |
| [`repositories/`](dafeiyu/repositories/) | 会话、消息、记忆/向量、身份别名、风格索引、系统缓存的 SQL 与事务；表结构见 [`schema.sql`](dafeiyu/repositories/schema.sql)。 |
| [`integrations/`](dafeiyu/integrations/) | `FeishuClient` 封装飞书 API；`LLMClient` 封装聊天、embedding、识图和生图。`DECISION_MODEL` 用于统一对话决策、主动插话多维打分、梗图选审与上下文压缩；`CHAT_MODEL` 用于其余文本生成。 |
| [`runtime.py`](dafeiyu/runtime.py) | 进程内会话锁、状态锁、压缩锁、旁听缓冲、待回复队列、风格去重窗口与后台任务跟踪；不是持久任务队列。 |
| [`web/`](dafeiyu/web/)、[`tools/`](dafeiyu/tools/) | 无构建原生管理前端；离线迁移、重建向量、源码打包工具不由请求路由自动执行。 |

主要调用方向为 `routes → services → repositories / integrations`，`domain` 提供纯规则，`app.py` 负责组装。这不是严格隔离的纯六边形架构：repository 也使用 domain/config/runtime，`FeishuClient` 也借助 `SystemRepository` 做缓存；以实际构造参数为准。

## 关键数据流

1. **直接回复**：`/feishu/webhook` 验 token、可选解密、事件去重 → 后台交由 `ReplyService` → `IncomingService` 忽略 `p2p` 私聊、识别群聊 `@` 并归一化文本/图片描述 → 分会话防抖合并与 `chat_lock` 串行落库 → 并行执行一次 `DECISION_MODEL` 统一决策（人物范围、意图、回复模式、记忆检索、联网搜索门控 `need_web_search`、主动话题回应）与风格检索 → 按需召回记忆 → `CHAT_MODEL` 生成文字（仅在 `web_search_enabled && need_web_search` 时挂搜索工具）→ `DeliveryService` 发飞书并记录 → 合格单条直接回复由 `DECISION_MODEL` 选图并审核。
2. **旁听与按 tick 主动插话**：非 `@` 群消息只进入已建立会话的 `observer_buffer` → 单进程内按会话串行取批和写库，写入失败时将该批放回队首 → `AutonomousService` 周期 tick（默认 60 秒，先检查定时内容）扫描有新鲜人类消息的会话 → 评估阶段不预召回向量记忆，由 `DECISION_MODEL` 对最近群聊输出四维分值 → 公式折算综合分并与软冷却动态门槛比较，通过后进入 `prepare_reply` 并行召回记忆和风格示例，分别保留原始查询和带群聊历史的风格查询，再生成发言，未达门槛可发轻量表情回应。
3. **双路记忆与定时日记/梦境**：较旧消息由 `DECISION_MODEL` 异步压缩为未归属上下文卡片；另一路每日 19:00 后先刷旁听缓冲，再按固定快照水位/长消息偏移用 `CHAT_MODEL` 同批产出身份别名、带主体/报告人/原文证据的个人卡片与当日日记草稿 → 整批校验后同事务提交 → 异步补建向量。定时梦境/日记由 `ScheduledService` 在配置窗口内独立准备并发布。
4. **Web 管理**：浏览器携带 `X-GM-Token` 调用 `/gm/*` → 校验明确的 `conversation_id` → 查询 repository 或复用相同发送/主动服务。`/gm/journal` 只读展示已发送日记/梦境与当日未发草稿，配图通过飞书 `image_key` 实时读取，不在本地另存。

## 关键状态与并发设计

- **单一人物事实源**：没有第二套人物简介副本。`identity_aliases` 保存按会话的别名断言历史，`memories` 保存个人事实键/证据/置信度/过期时间与 `superseded_by` 版本链。日记与事实共用原始人类消息，日记文字不进入人物证据。
- **独立水位与缓存**：`consolidation_state` 保存固定快照水位、长消息偏移与每日调用预算；`proactive_evaluations` 保存普通插话评估水位与上次尝试时间；`sys_cache` 复用保存当日日记草稿（`daily_diary:<cid>`）与定时发送状态（`scheduled:<cid>:<kind>`），不混入会话状态全量读写。
- **整理与定时并发隔离**：每日整理使用独立会话锁 + 全局并发 1，不持 `chat_lock`，成功后立即尝试发布当日日记；`ScheduledService` 按会话/类型串行，梦境准备在 `chat_lock` 外执行且全局限并发 1，最终发送前在 `chat_lock` 内复查窗口、待回复消息与 `@` 冲突。
- **直接回复优先**：同一会话的直接消息入队或对外发送尝试会推进进程内版本。普通插话在锁外评估和生成，持锁复查版本、待回复队列和冷却后发送。梗图后台审核、上传和发送，额外核对旁听版本。版本只用于丢弃过期结果，不能取消已在途的请求。
- **主动插话软冷却与防重**：普通主动插话不再使用长时间硬冷却锁死，仅保留 30 秒防连珠炮硬下限；之后门槛从高位线性回落到常规值（高分无 `@` 续接可连续接话），前次主动发言无人回应时拉长评估退避间隔。定时发送采用 `ready → sending → sent / uncertain` 保守防重状态机，结果不明或崩溃遗留 `sending` 均禁止自动/GM 重发。

## 架构边界

- **严格单 Worker**：锁、待回复队列、旁听缓冲和后台调度循环都在进程内存中，多进程部署会导致锁失效和重复发言。
- **外部发送非原子**：飞书投递与本地落库无法组成原子事务，Webhook 去重也不是持久队列；超时或崩溃时不保证 exactly-once，发送状态不明须先核对群聊记录。
- **Schema 3 强约束**：运行时只接受 schema 3；旧库走离线迁移写新文件，向量重建独立执行。见[当前数据决策](docs/decisions/0002-grounded-identity-schema3.md)。
- **配置与语义分离**：`.env` 提供密钥/模型/路径；`config/*.toml` 提供人设、prompt、运行参数与清洗后语料。prompt 意图不等于程序确定性保证。
- **启动与健康**：`lifespan` 启动风格索引与后台循环，退出时刷旁听缓冲并取消任务；风格初始化失败会降级运行；`/healthz` 不探测外部依赖。
- **隐私与管理**：`/web` 为静态页面，`/gm/*` 校验独立管理口令；应用无用户账号/角色体系，代理与 HTTPS 策略不在仓库内定义。
