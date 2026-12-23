# AGENTS.md

## 项目概览

`astrbot_plugin_stealer`（表情包小偷）是 AstrBot 插件。它从群聊收录表情包，通过视觉模型识别图片内容，根据聊天上下文搜索和发送表情，也支持待审核收录、外部源导入、WebUI 管理和 LLM 主动调用工具。

## 代码入口

| 入口 | 职责 |
| --- | --- |
| `main.py` | `Main` 组装服务，注册命令、事件、LLM 工具和 Web API。`initialize()` 完成运行目录和历史数据迁移、加载提示词和索引、启动后台任务。`terminate()` 关闭任务与服务。 |
| `core/config/config.py` | `PluginConfig` 管理插件配置、分类和角色档案。 |
| `core/db/` | `DatabaseService` 管理 SQLite（含连接复用与 `platform_assets.py` 平台资产/缓存表）。各仓储模块负责具体查询和写入，`IndexManager` 负责旧数据迁移、索引重建和检索刷新。 |
| `core/platforms/` | 统一平台能力层（`QQOfficialBackend`、`OneBotBackend`、`TelegramBackend`、`markdown_media.py`、`feedback.py`），负责能力探测、媒体缓存、最优投递与表态反馈。 |
| `core/events/`、`core/processing/` | `EventHandler` 接收图片事件，`ImageProcessorService` 负责去重、识图和入库，`ImageRenderService` 负责图片渲染和编码，`MemeSenderEngine` 负责自动发表情。 |
| `core/search/`、`core/tools/` | `MemeSelector` 统一选图和发送。检索、JEV 和角色隔离在 `core/search/`，LLM 工具流程在 `core/tools/`。 |
| `core/commands/`、`core/maintenance/` | 聊天命令分别交给对应处理器（含 `qq_import.py` QQ 采集与 `qq_review.py` 官机审图/翻页）。启动清理、定期清理和容量限制由维护服务负责。 |
| `plugin_api.py`、`api/`、`views/dashboard/` | `PluginAPI` 使用 `context.register_web_api()` 注册 `/astrbot_plugin_stealer/*` 路由。各 API 模块负责请求处理，页面使用仓库内的 Vue。 |
| `task_scheduler.py` | 管理插件的异步后台任务，卸载时取消并等待任务清理。 |

## 修改时要保留的行为

### 配置、存储和检索刷新

- 业务代码从 `plugin_config` 显式读取配置。用 `PluginConfig.update_config()` 一次保存普通配置和涉及的分类、角色文件。遇到未知字段或保存失败时整批失败，恢复文件和运行状态，调用方按返回值报告结果。
- SQLite 是正在使用的唯一黑名单数据源。收录和导入按哈希查重及查黑名单，状态和容量统计使用 SQL 聚合，批量操作按哈希查找所选记录。
- 发布图片使用 `safe_io.commit_image_file()` 或 `write_image_file()`，通过临时文件和回滚逻辑处理跨文件与数据库的失败。入库、选中项清理和分类删除共用 `DatabaseService.file_lock`，识图读文件时也要保护原图。入库和导入已经保存记录，调用方无需再保存返回的索引差量。
- 数据库迁移入口在 `core/db/schema.py`，版本号见 `DatabaseService.SCHEMA_VERSION`（当前为 10，含 `emoji_platform_asset`、`platform_media_cache` 与 `emoji_pending.platform_json`；平台资产不触发语义语料修订，随 `move_path` 迁移并级联删除）。运行期启用线程局部连接复用（带空闲上限）并在 `terminate()` 关闭。SQLite 和 Faiss 中的库内图片用相对于插件数据目录的路径，业务层读取时还原为绝对路径。旧库迁移在启动清理之前改写正式库、待审核和关联路径，新位置缺文件时保留旧记录并暂停启动清理。待审核数据的旧记录按已就绪处理。图库和检索语料的版本在数据库事务中更新，使用次数和收藏只影响图库版本。
- 索引快照携带读取基线，`sync_index()` 只合并相对基线的变化；只读检索与随机试发优先使用 `get_readonly_index_view()` 共享只读视图，避免全库深拷贝。缺失记录不会触发删除，删除走 `delete_index_paths()`。重建索引复用旧 JSON 加载器，按路径统计去重后的旧数据，合并时保留更完整的旧记录和现有数据库匹配优先级。
- 提交后的缓存失效和向量刷新由 `IndexManager` 统一处理，通过 `MemeSelector` 的公开入口取得嵌入服务和失效缓存。嵌入服务在读取待刷新任务前完成提供商探测和后端初始化。持久化的 `search_refresh` 队列按任务代次确认并重试。批量删除只通知一次刷新，数据库仍为每条变更记录任务。BM25 的缓存文件由 `MemeSearchEngine` 管理。

### 收录和外部源

- 飞书平台标识为 `lark`。`lark_steal_images` 默认关闭，开启后普通图片和富文本图片沿用收录及审核规则。QQ 官方平台同时涵盖 `qq_official` 与 `qq_official_webhook`，`qqofficial_steal_mode` 支持 `cdn_only`、`gif_only`、`all_images` 及基于附件元数据的 `smart`。强制收录 `/meme 偷` 与 `steal_meme` 支持从引用消息（`Reply.chain`）提取图片，OneBot 下支持 `/meme sync_qq_fav`、`/meme harvest`、`/meme album`、`/meme essence` 与合并转发拆包，统一进入待审核池；其中 `qq_fav` 审批通过后进入独立「QQ 表情包」分区，不占用自动淘汰配额。下载流式读取设字节上限，后台收录会先将内嵌图片交给队列快照，再清理临时文件。
- 普通消息的收录可交给 `BackgroundStealQueue`，移交任务前需先保存事件里的本地图片。强制抓取走即时处理。人工审核模式可以先保留未识图记录，通过后由 `PendingAnalysisWorker` 在现有调度器内完成识图。已就绪的记录直接发布。
- 待审核图片由 `core/processing/pending_promotion.py` 发布，后台任务和 HTTP 路由共用该入口。图片发布时复核分类，审批在同一 SQLite 事务中迁移元数据和来源关联。
- `validate_source_url()` 可能阻塞在 DNS。异步外部源请求、重定向和 GitHub ZIP 预检都通过 `asyncio.to_thread()` 完成这类检查，并保留 `_ValidatingResolver` 的连接时校验。目录条目规范化不发起 DNS。外部源数据格式见 `docs/external-sources.md`。

### 选图和发送

- 智能选图综合图上文字、角色、场景、BM25 和可选的向量召回，再按相似度等信号排序。BM25 使用 `rank-bm25`，编辑距离使用 RapidFuzz，最长公共子串使用 `difflib`。
- JEV 从确定性排序得到的最多 10 个候选中选择。`typesafe_model_id` 会先去除首尾空白，空值使用 `jev-latest`。兼容 System One 代理的地址通过 `typesafe_api_base_url` 配置。
- 人格角色隔离默认关闭。开启后用 AstrBot 的会话人格解析结果，经角色映射或人格 ID 匹配角色。当前角色无合适候选时回退通用库，JEV 在专属候选判定 `none` 时也可继续尝试通用候选。随机试发优先当前角色，发送前再解析并确认范围。收录阶段不会因隔离开关给图片分配角色。
- `on_llm_response` 和 `on_decorating_result` 共用自动发表情的调度入口，覆盖流式与普通回复，并确保同一轮最多调度一次。已有图片或已通过工具发送图片的回复应跳过自动发送。
- QQ 自定义表情回执超时时，停止改用普通图片补发。`send_meme` 将本轮标记为送达待确认，挡住再次调用和自动配图，使用统计和成功冷却只在确认送达后更新。OneBot 按 `get_version_info` 自动探测协议端能力（SnowLuma / NapCat 等），支持 `mface` 原生回放、SnowLuma `send_custom_face` 直发、可选 `file_uri` 直传与动态摘要、冷却表态降级及表态/回复撤回反馈（命中文本指令时调用 `stop_event()`）。QQ 官机复用 `file_info` TTL 缓存、按原消息或回调 `event_id` 独立计窗控制被动回复额度与单调 `msg_seq`，仅网络/超时/空回执视为状态待确认。
- 发送任务按会话跟踪来源。重入同一事件或消息 ID、OneBot 通知、机器人自己的消息都不取消待发送任务。真正的新用户消息按配置取消。发送前再核对来源和范围，旧任务退出时只能清理自己的状态。
- `ModelRequestGate` 按提供商控制识图和嵌入请求的启动间隔，共享 `Retry-After` 冷却，实时任务优先于后台批量分析。`reanalysis_concurrency` 默认 2，范围 1–8。
- 嵌入服务冷启动时等 `on_astrbot_loaded`，热重载时可在提供商就绪后立即调度。向量按模型和实际输出维度隔离。同一模型签名重启后可复用向量，Faiss 不可用时用 NumPy 余弦相似度继续检索。

### QQ 菜单

- `MemeMenuCommand` 管理 `/meme menu` 和随机试发。成员可查看状态和随机试发，设置、维护和 `list` 需要 AstrBot 管理员权限。随机试发复用 `MemeSelector`，发送前复核当前设置、文件和使用范围。文本回退使用会话唤醒前缀。
- `qq_menu.py` 构造原生回调按钮，`panel_actions.py` 映射操作、处理器和权限，`qq_review.py` 提供管理员 `/meme review` 按钮审图与 `/meme list` 翻页（可选 `qqbot-media://` 图文同屏，无权限时降级普通图片）。`QQPanelInteractions` 接入 WebSocket 和 Webhook，保留无关回调的处理职责，先应答 QQ 再复核会话、路由和当前权限，最后调度任务。需要在平台连接前订阅，既有 WebSocket 开启对应事件后要重连。
- 按钮令牌绑定创建者、会话和客户端，五分钟过期。刷新、切换栏目时保留活跃会话去重和忙碌状态。按钮权限和回调身份优先使用原始 QQ OpenID，AstrBot 管理员检查使用框架发送者 ID。
- `qq_callback_event.py` 浅拷贝事件和 SDK 外层对象，只替换当前交互的回复凭据。共享客户端保持原样。`[MemeMenu]` 日志用摘要区分面板发送、回调接收和拒绝原因，避免记录完整标识符。菜单上保留标题、状态和过期提示，详细用法写到文档。

### WebUI 和批量再分析

- WebUI 与 `/meme list` 共用 SQLite 分页，API 使用 `Main` 创建的完整数据库服务。原图和缩略图共用哈希查找，正式库优先于待审核池，正式库重复哈希按创建时间和路径选取。
- 正式库与待审核详情共用数据转换和模板，情绪文案统一使用 `EmotionLabels`。图库详情就地编辑，用户确认保存。WebUI 的分类筛选和计数包含副情绪，聊天命令沿用主分类语义。批量改主分类时移除旧主情绪，删除分类时同步处理两库的副情绪和待审核主分类。审核结果和后台识图写入前共用分类删除用的文件锁并复核分类。
- `BatchReanalysisService` 在现有调度器维护单个批次。`api/reanalysis.py` 负责 HTTP 参数与响应，`batch_reanalysis.js` 负责页面状态和不重叠的轮询。单图预览和批量任务共用 `library_analysis.analyze_library_image()`。输入、找不到资源和冲突分别映射为对应 HTTP 错误，意外错误返回 500。
- 批量结果待用户单张或批量保存、丢弃。缺失语义模式按图库、分类、角色和收藏筛选，只补空字段，保留主分类与角色。轮询只取概况，对比明细按需加载。保存只写分析字段，并在 SQLite 事务中校验分析前的值。失败重试留在原批次，待审结果不能被新批次覆盖。取消时让进行中的识图结束，卸载等待用户已确认的写入，重启后不恢复未保存结果。
- 「跟随宿主」「黑夜」「白天」在 AstrBot iframe 中可以透出宿主背景。浏览器色彩方案跟随宿主深浅，页面配色按所选主题计算。旧的 `palette` 偏好按 `auto` 读。
- 新配置同步更新 `_conf_schema.json` 和 `core/config/config.py`。涉及界面或元数据文案时同步检查 `.astrbot-plugin/i18n/`。识图提示词见 `prompts.json`，文件缺失时使用 `PromptManager` 的内置文本。

## 开发与验证

- 要在 AstrBot 里联调，把仓库克隆或链接到 AstrBot 的 `data/plugins/`。重载插件并配置视觉模型。支持的平台和 AstrBot 最低版本以 `metadata.yaml` 为准。运行数据目录由 `StarTools.get_data_dir()` 解析。
- 插件额外依赖见 `requirements.txt`，包括 Pillow、RapidFuzz 和 Faiss。测试和检查依赖见 `requirements-dev.txt`。AstrBot 提供 aiohttp、Pydantic、NumPy 和 `rank-bm25` 等运行依赖。
- `tests/conftest.py` 统一安装 AstrBot 测试替身。新增框架导入时按需补齐共享替身，避免单个用例全局替换模块。测试应离线运行。再分析 HTTP 测试使用真实 Quart 路由、图片处理服务和临时 SQLite，仅替换模型调用等外部依赖。
- 从仓库根目录运行与改动有关的检查。注释和文档字符串用简体中文说明当前行为。LLM 工具描述会影响模型调用，修改时同时检查调用行为。

```powershell
# 运行相关测试文件，或用完整节点名运行单个测试
python -m pytest tests/test_database_service.py -q
python -m pytest tests/test_database_service.py::TestDatabaseInit::test_init_creates_database_file -v

# 运行与 CI 一致的 Python 静态检查
python -m ruff check --isolated --select E4,E7,E9,F --ignore E402 main.py plugin_api.py task_scheduler.py api core tests scripts

# 检查版本号、发布说明和必要文件
python scripts/release.py validate
```

## Git 与发布

- 不要提交本地运行数据、临时预览或个人工具配置（由 `.gitignore` 过滤）；改动代码时同步维护对应的 `tests/` 用例与对外文档（如 `README.md`、`docs/external-sources.md`）。
- 提交信息使用英文前缀（如 `feat:`、`fix:`、`docs:`、`refactor:`）配合简洁的中文标题与正文，只写实际改动和已完成的检查，不附加 AI 署名尾注；推送前按需确认范围。
- 发布说明记录功能、行为、配置和用法的变化，纯修复版本也可独立发布。
- CI 在 Pull Request 或手动触发时运行 Python 3.12 / 3.13 检查，安装包构建检查运行在 Python 3.12。
- `master` / `main` 分支上 `metadata.yaml` 版本号递增的推送会触发 Release 工作流；手动触发时仅在启用 `publish` 后创建标签与正式发布。发行包取自 `git archive HEAD`，打包范围由 `.gitattributes` 控制。
- 正式安装包、ZIP 与 SHA-256 由 GitHub Actions 统一构建与校验；本地发布前验证使用 `python scripts/release.py validate`。
