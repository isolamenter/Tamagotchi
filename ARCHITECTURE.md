# 大肥鱼 3.0 架构

大肥鱼是一个单进程异步 Python 服务。HTTP、后台调度和管理 UI 共用 `AppContainer`；SQLite（schema 3）存储会话与记忆，外部副作用集中在飞书和模型集成中。

应用版本由 [`dafeiyu.__version__`](dafeiyu/__init__.py) 提供，健康检查、OpenAPI、管理接口和发布包共用该值。数据库 schema 3 与飞书事件、卡片协议 2.0 各自独立。仅更新应用版本无需迁移已有的 schema 3 数据库。

## 模块与依赖

| 模块 | 职责与边界 |
| --- | --- |
| [`app.py`](dafeiyu/app.py)、[`config.py`](dafeiyu/config.py) | 组合根：读取 `.env`/TOML、创建数据库与服务、注册路由、通过 `lifespan` 管理后台循环与退出清理。导入模块本身不开库。 |
| [`routes/`](dafeiyu/routes/) | 飞书回调、健康检查、管理鉴权/API（`/gm/*`）、静态工作台入口（`/web`）；只调用容器，不承担模型编排。 |
| [`services/`](dafeiyu/services/) | `incoming` 忽略私聊并归一化群聊输入；`reply` 直接回复；`observer` 旁听缓冲落库；`autonomous` 快速续接、周期调度与多维打分；`scheduled` 定时日记/梦境准备与防重状态机；`daily_life` 编排每日任务，`consolidation` 负责独立整理，`publication` 负责联动写作；`memory` 上下文压缩与人物定向召回；`style` 风格检索；`delivery` 对外发送与记录。 |
| [`domain/`](dafeiyu/domain/) | 上下文包装、回复解析、状态/时间规则、记忆格式与向量运算、风格与梗图规则；不直接访问飞书或数据库。 |
| [`repositories/`](dafeiyu/repositories/) | 会话、消息、记忆/向量、身份别名、风格索引、系统缓存的 SQL 与事务；表结构见 [`schema.sql`](dafeiyu/repositories/schema.sql)。 |
| [`integrations/`](dafeiyu/integrations/) | `FeishuClient` 封装飞书 API；`LLMClient` 封装聊天、embedding、识图和生图。`DECISION_MODEL` 用于统一对话决策、主动插话多维打分、梗图选审与上下文压缩；`LONG_TERM_MODEL` 负责可选的每日反思或联动整理，`CHAT_MODEL` 用于其余文本生成。 |
| [`runtime.py`](dafeiyu/runtime.py) | 进程内会话锁、状态锁、压缩锁、旁听缓冲、待回复队列、风格去重窗口与后台任务跟踪；不是持久任务队列。 |
| [`web/`](dafeiyu/web/)、[`tools/`](dafeiyu/tools/) | 无构建原生管理前端；离线迁移、重建向量、源码打包工具不由请求路由自动执行。 |

主要调用方向为 `routes → services → repositories / integrations`，`domain` 提供纯规则，`app.py` 负责组装。这不是严格隔离的纯六边形架构：repository 也使用 domain/config/runtime，`FeishuClient` 也借助 `SystemRepository` 做缓存；以实际构造参数为准。

## 关键数据流

1. **直接回复**：`/feishu/webhook` 验 token、可选解密、事件去重 → 后台交由 `ReplyService` → `IncomingService` 忽略 `p2p` 私聊、识别群聊 `@` 并归一化文本/图片描述 → 分会话防抖合并与 `chat_lock` 串行落库 → 风格检索与人物分支并行 → 无待办纯问候显式关闭记忆向量查询和联网，其余请求由 `DECISION_MODEL` 统一决策 → [按消息保存称呼变更](dafeiyu/repositories/address_repo.py)，按稳定身份生成可用称呼表 → 按需召回记忆和可核对的短引文 → `CHAT_MODEL` 生成文字（仅在 `web_search_enabled && need_web_search` 时挂搜索工具）→ `DeliveryService` 发飞书并记录 → 合格单条直接回复由 `DECISION_MODEL` 选图并审核。
2. **旁听和参与判断**。已有会话的旁听消息进入缓冲，按会话串行落库，写入失败放回队首。近期互动或明确引用触发合并等待，普通周期 tick 先检查定时任务。两条路径共用会话级评估锁，`AutonomousService` 给历史消息编号并补引用，`domain/participation.py` 校验模型选择的目标、话题状态、参与方式与四维分数。回复按目标和被引用者召回记忆。独立邀请仅用获选的公开愿望和人设生成。
3. **默认模式的记忆与定时内容**。较旧消息由 `DECISION_MODEL` 异步压缩为未归属上下文卡片；另一路每日 19:00 后先刷旁听缓冲，再按固定快照水位/长消息偏移用 `CHAT_MODEL` 同批产出身份别名、带主体/报告人/原文证据的个人卡片与当日日记草稿 → 整批校验后同事务提交 → 异步补建向量。定时梦境/日记由 `ScheduledService` 在配置窗口内独立准备并发布。
4. **默认模式的每日反思**。周期任务独立调度 [ReflectionService](dafeiyu/services/reflection_service.py)，按群冻结双向消息区间。Sol 只输出带引用的认知变更。[领域校验](dafeiyu/domain/reflection.py) 后由 [ReflectionRepository](dafeiyu/repositories/reflection_repo.py) 在 schema 3 的 `sys_cache` 内事务切换版本。当前版、在途分段、撤回与发送结果、核对进度分别使用 `reflection`、`reflection_job`、`reflection_marks`、`reflection_checks` 加会话 ID。模型调用全局串行，不持聊天锁。直接回复和群聊参与沿用现有 Decision 请求筛选候选，聊天模型只读被选中的建议，投递服务记录实际使用的意图。反思不写人物事实、压缩进度或定时发布状态。
5. **每日联动**。自动与 GM 检查都进入 [DailyLifeService](dafeiyu/services/daily_life_service.py)，按群选择已冻结的任务或当前模式。联动时 Sol 读取一次双向快照，逐行标出事实、反思、当期日记的证据资格。[分段提案](dafeiyu/domain/daily_life.py) 经过原有事实和反思校验以及创作、公开素材校验后，由 [DailyLifeRepository](dafeiyu/repositories/daily_life_repo.py) 在同一个 SQLite 事务提交。提交后补向量。Chat 的[公开写作](dafeiyu/services/publication_service.py)和定时投递分别重试。
6. **实时使用**。直接回复和参与判断沿用同一次 Decision 请求。活跃近况与按名命中的共同作品来自 [creation_repo](dafeiyu/repositories/creation_repo.py)。发送前重新核对群、版本、相关新消息与使用记录。独立邀请只在普通周期评估，快速续接与直接回复不带邀请候选。
7. **Web 管理**。浏览器携带 `X-GM-Token` 调用 `/gm/*` → 校验明确的 `conversation_id` → 查询 repository 或复用相同发送/主动服务。`/gm/journal` 只读展示已发送日记/梦境与当日未发草稿，配图通过飞书 `image_key` 实时读取，不在本地另存。

## 飞书接入与成员操作

- [事件分发](dafeiyu/services/feishu_events.py) 在同一个 SQLite 写事务里登记事件与最少的收件内容。按应用、租户、事件 ID 去重，消息另按群与平台 ID 登记。收到确认后在后台按入库顺序启动处理，重启复查群资格后恢复，核查范围含尚未建会话的首批收件和停用群。首批输入先按群串行判定首条有效 @，确认后才处理后续旁听。正文合批按话题串行解析，不同话题分别生成。旁听落库与移除待处理记录同事务完成。直接输入逐条核对合批投递标识，无预留的失败可退避重试。停用会使旧任务失效，核群期间保留到期活动。
- [平台记录](dafeiyu/repositories/feishu_records.py) 使用 `link` 保存原始引用、根消息、话题和媒体，`answer` 关联整批真人消息，`delivery` 在请求前为每次投递预留 UUID。确认平台回执和本地记录后记为已发送。图片、贴纸与朗读不会新增多份真人经历。表情按目标和操作时间合并，最多保留七天，未知目标只等待两分钟。
- [撤回和本人限制](dafeiyu/repositories/visibility.py) 在事务中标记不可用的原文、别名和记忆，撤销派生材料并更新版本。入模、封存及投递均有复查。收件中的文字和富文本在核对撤回投稿指令前暂停公开使用，核对状态与投稿撤回同事务写入。已发布内容、草稿和引用链按消息与作品版本关联排除，缺乏来源的旧版本保守隐藏。原文与发送回执仍留在本地供管理核对。
- [征集服务](dafeiyu/services/campaign_service.py) 对同步回调只做规则校验、事务与本人提示。已确认的操作和版本保存在 `campaign`、`campaign_entry`、`campaign_due`，只重试展示更新。GM 负责开始征集和审核征名。已采用的征名以本群、活动和投稿版本生成稳定的匿名作品标识，支持按名召回。联动写作和聊天投递将实际来源与本地助手记录放在同一事务保存。作品公开记录与普通聊天使用记录分开。
- [小屋](dafeiyu/services/house_service.py) 的 OAuth 状态和短期登录会话仅在本进程内。每次请求同时检查登录者、群和机器人资格。媒体下载后再次检查，公开回顾、本人投稿和本人证据通过专用字段返回。更正单独持久化，已有事实保持来源链。

## 关键状态与并发设计

- **单一人物事实源**：没有第二套人物简介副本。`identity_aliases` 保存按会话的别名断言历史，`memories` 保存个人事实键/证据/置信度/过期时间与 `superseded_by` 版本链。日记与事实共用原始人类消息，日记文字不进入人物证据。
- **独立水位与缓存**：`consolidation_state` 保存固定快照水位、长消息偏移与每日调用预算；`proactive_evaluations` 保存普通插话评估水位与上次尝试时间；`sys_cache` 复用保存当日日记草稿（`daily_diary:<cid>`）与定时发送状态（`scheduled:<cid>:<kind>`），不混入会话状态全量读写。
- **按群持久状态**。`sys_cache` 的业务键使用本地会话 ID，不可整体清理。`chat_type` 控制群聊准入，`parent` 加本地消息 ID 保存已解析的引用与梦境来源。`life_job` 保存未生效分段和两个起点，`life_budget` 记录自然日尝试数，`life_cycle` 记录已完成周期。`creations`、`creation_marks` 分开保存创作和实际使用结果。`public_materials` 只给独立写作使用，不能直接投递。确认撤回与核对进度同事务更新。
- **整理与定时并发隔离**：每日整理使用独立会话锁 + 全局并发 1，不持 `chat_lock`，成功后立即尝试发布当日日记；`ScheduledService` 按会话/类型串行，梦境准备在 `chat_lock` 外执行且全局限并发 1，最终发送前在 `chat_lock` 内复查窗口、待回复消息与 `@` 冲突。
- **直接回复优先**。直接消息入队和对外发送尝试推进会话版本，使旧插话失效。评估和生成在聊天锁外完成。期间有新旁听时最多复核一次，发送前持聊天锁复查两个版本、待回复队列和间隔。已经开始的网络请求无法撤回。
- **插话节奏与防重**。快速续接受独立最短间隔、滚动次数和高置信度限制。普通插话保留 30 秒最短间隔、动态门槛和无人回应退避。快速判断未命中时只推进进程内快速评估进度，普通周期仍可评估，命中后共享持久评估进度。定时发送采用 `ready → sending → sent / uncertain` 保守防重状态机。

## 架构边界

- **严格单 Worker**：锁、待回复队列、旁听缓冲和后台调度循环都在进程内存中，多进程部署会导致锁失效和重复发言。
- **外部发送非原子**：飞书投递与本地落库无法组成原子事务，Webhook 收件持久化和投递预留减少丢失与重发。超时或崩溃时不保证 exactly-once，发送状态不明须先核对群聊记录。
- **Schema 3 强约束**：运行时只接受 schema 3；旧库走离线迁移写新文件，向量重建独立执行。见[当前数据决策](docs/decisions/0002-grounded-identity-schema3.md)。
- **配置与语义分离**：`.env` 提供密钥/模型/路径；`config/*.toml` 提供人设、prompt、运行参数与清洗后语料。prompt 意图不等于程序确定性保证。
- **启动与健康**：`lifespan` 启动风格索引与后台循环，退出时刷旁听缓冲并取消任务；风格初始化失败会降级运行；`/healthz` 不探测外部依赖。
- **隐私与管理**：`/web` 为静态页面，`/gm/*` 校验独立管理口令；成员端 `/house/*` 通过独立的飞书 OAuth、群范围 Cookie 和实时成员核验提供受限视图。GM 口令不下发给成员。
