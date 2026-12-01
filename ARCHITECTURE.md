# 架构

大肥鱼是一个单进程异步 Python 服务。HTTP、后台调度和管理 UI 共用应用容器；SQLite 存储会话与记忆，外部副作用集中在飞书和模型集成中。

## 模块与依赖

| 模块 | 职责与边界 |
| --- | --- |
| [`app.py`](dafeiyu/app.py)、[`config.py`](dafeiyu/config.py) | 组合根：读取环境/TOML、创建数据库与服务、注册路由、管理生命周期。导入模块本身不开库，创建应用时才初始化。 |
| [`routes/`](dafeiyu/routes/) | 飞书回调、健康检查、管理鉴权/API、静态工作台入口；调用容器，不承担模型业务编排。 |
| [`services/`](dafeiyu/services/) | `incoming` 归一化输入；`reply` 直接回复；`observer` 批量旁听；`autonomous` 编排周期/事件检查与普通插话；`scheduled` 独立调度日记/梦境及持久化准备、发送状态；`consolidation` 整理记忆并生成日记草稿；`memory` 压缩/人物定向召回；`style` 选例；`delivery` 对外发送与发送后记录。 |
| [`domain/`](dafeiyu/domain/) | 上下文包装、回复解析、状态规则、记忆格式/向量运算、风格与梗图选择规则；不直接访问飞书或数据库。 |
| [`repositories/`](dafeiyu/repositories/) | 会话、消息、记忆/向量、风格索引、系统缓存的 SQL 与事务；表结构见 `schema.sql`。 |
| [`integrations/`](dafeiyu/integrations/) | `FeishuClient` 封装飞书 API；`LLMClient` 封装聊天、embedding、识图和生图的 provider 差异；主动插话判断、梗图复核和人物指代路由使用独立 `DECISION_MODEL`，其他文本任务使用 `CHAT_MODEL`，共用 provider。 |
| [`runtime.py`](dafeiyu/runtime.py) | 进程内会话锁、压缩锁、缓冲、防抖任务和后台任务跟踪，不是持久任务队列。 |
| [`web/`](dafeiyu/web/)、[`tools/`](dafeiyu/tools/) | 无构建前端调用 `/gm/*`；离线迁移、重建向量、源码打包工具不由请求路由自动执行。 |

主要调用方向为 routes → services → repositories / integrations；domain 提供规则，app 负责组装。不是严格的“纯六边形架构”：repository 也使用 domain/config/runtime，飞书 client 使用 system repository 做缓存；以实际构造参数为准，不宣称层间完全隔离。

## 关键数据流

1. **接收与回复**：`/feishu/webhook` 验 token、可选解密、登记事件去重 → 后台交给 `ReplyService` → `IncomingService` 识别私聊/@、归一化文本与图片描述 → 分会话防抖/串行处理 → 保存用户消息 → 拼装近期上下文、记忆与风格示例 → 模型生成 → `DeliveryService` 发飞书并记录成功结果。
2. **旁听与主动发言**：未直接寻址的消息只进入已建立会话的旁听缓冲 → 批量落库 → 事件插话或周期循环评估。定时梦境/日记与普通主动插话使用不同触发门槛，详见[聊天规格](docs/specs/conversation.md)。
3. **记忆与日记**：较旧消息经压缩形成未归属上下文卡片；另一路每日先落库旁听缓冲，再按原始消息 ID/分段偏移整理身份别名、带主体/报告人/证据的个人卡片与日记草稿 → 同事务保存 → 后台生成记忆向量。召回按真实主体与主题选择，日记只供后续发布。原文、处理位置、卡片和向量是不同数据层，详见[记忆规格](docs/specs/memory.md)。
4. **管理**：浏览器携带独立 `X-GM-Token` → GM 路由校验明确的 `conversation_id` → 查询 repository 或调用相同发送/主动服务。界面是管理工具，不是独立聊天后端。日记梦境预览（`/gm/journal`）只读：已发送项来自发送成功后才写入的 `messages`（source 为 diary/dream），配图按“同会话、同正文、60 秒内先写入”关联 `published_cards`，未关联的卡片保留但类型标为未记录；未发送项只有 `daily_diary` 中最近一天的草稿。配图通过飞书按 image_key 实时读取，读不到时如实提示，不在本地另存图片。

人物数据没有第二套事实副本：`identity_aliases` 保存按会话的别名断言历史，`memories` 保存个人信息键/证据/置信度/过期与 supersession。`consolidation_state` 管理独立固定快照水位、长消息偏移和每日调用预算；`proactive_evaluations` 仅记录普通插话（包括“不说话”）的评估水位；`sys_cache` 的 `scheduled:<conversation_id>:<kind>` 分别保存日记、梦境最近一天的评估水位、尝试时间、正文/配图和发送状态。它们不混进对话状态的全量读改写。

整理使用独立会话锁与全局单个整理调用并发槽，不持 `chat_lock`。同一调用返回别名、记忆和可为空的日记，先整批引用/类型校验，再在一个 SQLite 事务提交别名、个人事实版本、日记草稿与处理位置；向量异步失败不撤销事实，既有 reembed 可补建。日记复用 `sys_cache` 的 `daily_diary:<conversation_id>` 保存最近一日的日期、正文、证据与快照完成标记，不改 schema。分批中有新候选就替换草稿，为空则保留同日已有候选；固定快照全部完成后才可发送。

周期循环分别跟踪每会话的整理任务与发言任务，不再串行等待其他会话的完整发言链路；整理成功后立即检查日记发布，成功批次不受失败退避间隔限制。日记只读取当日已完成快照的保存结果，发送阶段不重新生成。事件路径也先检查定时内容；没有可发送日记或语义否决时普通参与仍独立评估。

`ScheduledService` 按会话/类型串行任务，梦境昂贵准备全局限并发 1，等待后复查活动和窗口；正文与图片准备不持聊天锁。最终发送在会话锁内复查日期、窗口、活动、冷却及待回复消息；定时发言更新本次话题并标为尚未获回应。发送前持久写入 `sending`，成功后记 `sent`；飞书明确拒绝恢复 `ready`，结果不明记 `uncertain`。崩溃遗留的 `sending` 同样禁止自动/GM 重发；这是一项保守防重保护，不是持久后台任务队列或 exactly-once 保证。

日记与事实共同使用原始人类消息，日记文字不进入人物证据；旧积压可整理记忆，但不作为今日日记素材。

## 架构边界

- **单 worker**：锁、待回复队列和旁听缓冲都在内存；每个进程还会启动自己的调度循环。不能仅靠 SQLite 宣称多进程无重复发言。
- **外部发送不是数据库事务**：飞书投递与本地记录不能原子提交；Webhook 去重也不是持久任务队列。超时或崩溃时不得假设 exactly-once，发送状态不明应先核对群聊记录。
- **持久化**：只接受 schema 3；迁移写新库，向量重建独立执行。依据与后果见[当前数据决策](docs/decisions/0002-grounded-identity-schema3.md)。
- **配置与语义**：`.env` 提供密钥/模型/路径；TOML 提供人格、prompt、运行参数和清洗后语料。prompt 意图不等于程序已保证的行为。
- **启动与健康**：生命周期启动风格索引和自主循环，退出时刷旁听缓冲并取消任务。风格初始化失败会记录降级状态；`/healthz` 不检查外部依赖。
- **隐私与管理**：`/web` 可加载静态页面，`/gm/*` 才校验独立管理口令；应用没有用户账号/角色权限系统。真实代理、HTTPS 与网络访问策略不在仓库中定义。
