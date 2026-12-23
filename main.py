import asyncio
import json
import shutil
from pathlib import Path
from typing import Any

from PIL import Image

from astrbot.api import AstrBotConfig, logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.event.filter import (
    EventMessageType,
    PermissionType,
    PlatformAdapterType,
)
from astrbot.api.message_components import Image as MessageImage
from astrbot.api.star import Context, Star

from .core.commands.command_handler import CommandHandler
from .core.commands.image_mgmt_command import ImageManagementCommand
from .core.commands.meme_menu_command import MemeMenuCommand
from .core.commands.index_rebuild_command import IndexRebuildCommand
from .core.commands.target_filter_command import TargetFilterCommand
from .core.config.config import PluginConfig
from .core.db.database_service import DatabaseService
from .core.search.meme_selector import MemeSelector
from .core.events.event_handler import EventHandler
from .core.events.meme_sender_engine import MemeSenderEngine
from .core.processing.library_reanalysis import BatchReanalysisService
from .core.db.index_manager import IndexManager, refresh_search_entries, refresh_search_entry
from .core.processing.natural_emotion_analyzer import NaturalEmotionAnalyzer
from .core.processing.image_processor_service import ImageProcessorService
from .core.processing.image_render_service import ImageRenderService
from .core.maintenance.service import MaintenanceService
from .core.sources.source_service import SourceService
from .task_scheduler import TaskScheduler
from .plugin_api import PluginAPI
from .core.tools.meme_search_tool import MemeSearchToolWorkflow
from .core.tools.meme_steal_tool import MemeStealToolWorkflow

try:
    import aiofiles  # type: ignore
except ImportError:
    aiofiles = None


class Main(MemeSearchToolWorkflow, MemeStealToolWorkflow, Star):
    """表情包偷取与发送插件。

    功能：
    - 监听消息中的图片并自动保存到插件数据目录
    - 使用当前会话的多模态模型进行情绪分类与标签生成
    - 建立分类索引，支持自动与手动在合适时机发送表情包
    """

    # 常量定义
    BACKEND_TAG = "emoji_stealer"
    SEARCH_MEME_TOOL_NAME = "search_meme"
    SEND_MEME_TOOL_NAME = "send_meme"

    # 时间间隔常量（单位：秒）
    RAW_CLEANUP_INTERVAL_SECONDS = 30 * 60  # 30分钟
    CAPACITY_CONTROL_INTERVAL_SECONDS = 60 * 60  # 60分钟

    # 超时和处理常量
    IMAGE_PROCESSING_TIMEOUT_SECONDS = 120  # 图片处理超时时间（GIF动图处理需要更长时间）
    MAX_SEARCH_RESULTS = 5  # 搜索表情包最大返回数量（避免 FC 输出过长）
    AUTO_EMOJI_COOLDOWN_SECONDS = 20  # 同一会话自动发表情的最短间隔


    def __init__(self, context: Context, config: AstrBotConfig | None = None):
        super().__init__(context)

        # 初始化插件配置
        self.plugin_config = PluginConfig(config, context)

        self.base_dir: Path = self.plugin_config.data_dir
        self.raw_dir: Path = self.plugin_config.raw_dir
        self.categories_dir: Path = self.plugin_config.categories_dir
        self.cache_dir: Path = self.plugin_config.cache_dir

        # 配置统一通过 self.plugin_config 读取（pydantic 模型）。

        # 初始化核心服务类
        self.db_service = DatabaseService(self.cache_dir / "emoji.db", data_root=self.base_dir, reuse_connections=True)
        self.source_service = SourceService(self)
        self.command_handler = CommandHandler(self)
        self.image_commands = ImageManagementCommand(self)
        self.menu_commands = MemeMenuCommand(self)
        self.index_commands = IndexRebuildCommand(self)
        self.target_commands = TargetFilterCommand(self)
        self.web_server = None

        self.event_handler = EventHandler(self)
        self.image_processor_service = ImageProcessorService(self)
        self.image_render_service = ImageRenderService(self)
        self.meme_selector = MemeSelector(self)
        self.task_scheduler = TaskScheduler()

        # 初始化自然语言情绪分析器
        self.emotion_analyzer = NaturalEmotionAnalyzer(self)

        self.index_manager = IndexManager(self)
        self._emoji_sender_engine = MemeSenderEngine(self)
        self.maintenance = MaintenanceService(self)
        self.batch_reanalysis = BatchReanalysisService(
            self.db_service, self.image_processor_service, self.plugin_config,
            self.task_scheduler, lambda path: refresh_search_entry(self, path),
            on_batch_updated=lambda paths: refresh_search_entries(self, paths),
        )
        self.plugin_api = PluginAPI(self)
        self.plugin_api.register(context)

        # 运行时属性
        self._terminated: bool = False  # 终止标志位，防止重复清理

    def _load_vision_provider_id(self) -> str:
        """加载视觉模型提供商ID。"""
        provider_id = getattr(self.plugin_config, "vision_provider_id", "")
        return str(provider_id).strip() if provider_id else ""

    def _apply_prompts(self, prompts: dict) -> None:
        """应用提示词配置。"""
        for key, value in prompts.items():
            setattr(self, key, value)
        final_prompts = self.plugin_config.get_prompts(prompts)
        self.image_processor_service.update_config(
            emoji_classification_prompt=final_prompts.get("emoji_classification_prompt"),
            emoji_classification_with_filter_prompt=final_prompts.get(
                "emoji_classification_with_filter_prompt"
            ),
        )

    def _auto_merge_existing_categories(self) -> None:
        """自动合并已存在的分类目录到配置中。

        注意：基于用户当前已加载的 categories（来自 categories.json）而非
        DEFAULT_CATEGORIES 作为合并基线。这样用户主动删除的预定义类别不会
        被重新加回，仅自动发现磁盘上用户未配置的自定义类别。
        """
        current = list(self.plugin_config.categories or [])
        # 兼容：若 categories 尚未加载，回退到已存储配置或默认列表
        if not current:
            current = list(getattr(self.plugin_config, "categories", None) or [])
        if not current:
            current = list(getattr(self.plugin_config, "DEFAULT_CATEGORIES", []) or [])
        current_set = set(current)
        protected = set(getattr(self.plugin_config, "DEFAULT_CATEGORIES", []) or [])
        discovered: set[str] = set()
        try:
            if self.categories_dir.exists():
                for child in self.categories_dir.iterdir():
                    if not child.is_dir():
                        continue
                    key = child.name.strip()
                    if not key or key == "unknown":
                        continue
                    try:
                        if any(p.is_file() for p in child.iterdir()):
                            discovered.add(key)
                    except OSError:
                        discovered.add(key)
        except Exception as e:
            logger.warning(f"[Config] 扫描分类目录时出错: {e}")
        try:
            index = (
                self.db_service.get_index_cache_readonly()
                if self.db_service.count_total() > 0
                else {}
            )
            for meta in index.values():
                if not isinstance(meta, dict):
                    continue
                cat = str(meta.get("category", "")).strip()
                if not cat or cat == "unknown":
                    continue
                discovered.add(cat)
        except Exception as e:
            logger.warning(f"[Config] 从索引合并分类时出错: {e}")
        to_add = sorted(
            cat
            for cat in (discovered - current_set)
            # 仅自动发现「自定义」类别；用户已删除的预定义类别即使磁盘上
            # 仍有残留文件也不会被重新加回（避免重启后复活已被删除的预定义分类）。
            if cat not in protected
        )
        if not to_add:
            return
        merged_categories = current + to_add
        self.update_config({"categories": merged_categories})
        self.plugin_config.ensure_category_dirs(to_add)

    def _validate_config(self) -> bool:
        """验证配置参数的有效性。"""
        cfg = self.plugin_config
        errors = []
        fixed = []
        fixed_values = {}
        if not isinstance(cfg.max_reg_num, int) or cfg.max_reg_num <= 0:
            errors.append("最大表情数量必须大于0的整数")
            fixed.append("最大表情数量已重置为100")
            fixed_values["max_reg_num"] = 100
        if not isinstance(cfg.meme_chance, (int, float)) or not (0 <= cfg.meme_chance <= 1):
            errors.append("表情发送概率必须在0-1之间")
            fixed.append("表情发送概率已重置为0.4")
            fixed_values["meme_chance"] = 0.4
        if cfg.steal_mode not in ("probability", "cooldown"):
            errors.append(f"偷图模式 '{cfg.steal_mode}' 无效，必须为 probability 或 cooldown")
            fixed.append("偷图模式已重置为 probability")
            fixed_values["steal_mode"] = "probability"
        if not isinstance(cfg.steal_chance, (int, float)) or not (0 <= cfg.steal_chance <= 1):
            errors.append("偷图概率必须在0-1之间")
            fixed.append("偷图概率已重置为0.6")
            fixed_values["steal_chance"] = 0.6
        if not isinstance(cfg.steal_pool_capacity, int) or cfg.steal_pool_capacity < 10:
            errors.append("待审核池容量必须是不小于10的整数")
            fixed.append("待审核池容量已重置为200")
            fixed_values["steal_pool_capacity"] = 200
        source_limits = {
            "external_source_max_items": (1, 20_000, 2000),
            "external_source_max_image_bytes": (1024, 1024 * 1024 * 1024, 32 * 1024 * 1024),
            "external_source_max_archive_bytes": (
                1024,
                8 * 1024 * 1024 * 1024,
                1024 * 1024 * 1024,
            ),
            "external_source_max_uncompressed_bytes": (
                1024,
                16 * 1024 * 1024 * 1024,
                4 * 1024 * 1024 * 1024,
            ),
            "external_source_max_pixels": (1, 200_000_000, 40_000_000),
        }
        for name, (minimum, maximum, default) in source_limits.items():
            value = getattr(cfg, name, default)
            if not isinstance(value, int) or not minimum <= value <= maximum:
                errors.append(f"外部源限制 {name} 超出安全范围")
                fixed_values[name] = default
        if any(name in fixed_values for name in source_limits):
            fixed.append("外部源资源限制已恢复为安全默认值")
        if errors:
            logger.warning(f"配置验证发现问题: {'; '.join(errors)}")
        if fixed:
            logger.info(f"配置已自动修复: {'; '.join(fixed)}")
            try:
                self.update_config(fixed_values)
            except Exception as e:
                logger.error(f"持久化配置修复失败: {e}")
        return True

    def _get_event_handler(
        self,
        *,
        log_message: str | None = None,
        log_level: str = "warning",
    ):
        """获取可用的 EventHandler 实例，集中记录缺失日志。"""
        event_handler = getattr(self, "event_handler", None)
        if event_handler is None and log_message:
            if log_level == "debug":
                logger.debug(log_message)
            elif log_level == "error":
                logger.error(log_message)
            else:
                logger.warning(log_message)
        return event_handler

    def _safe_create_task(self, coro, *, name: str = "") -> asyncio.Task:
        """创建 fire-and-forget task，并复用 TaskScheduler 的异常日志。"""
        return TaskScheduler.create_detached_task(coro, name=name)

    async def _migrate_legacy_category_storage(self) -> None:
        """迁移旧中文分类目录、SQLite 分类字段和待审核分类。"""
        mapping = self.plugin_config.get_legacy_category_key_map()
        if not mapping:
            return

        db = self.db_service
        image_exts = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp"}
        index = db.get_index_cache_readonly() if db else {}

        for old_key, new_key in mapping.items():
            if old_key == new_key:
                continue
            old_dir = self.categories_dir / old_key
            new_dir = self.plugin_config.ensure_category_dir(new_key)

            for stored_path, meta in list(index.items()):
                if not isinstance(meta, dict):
                    continue
                path_obj = Path(stored_path)
                in_old_dir = path_obj.parent.name.casefold() == old_key.casefold()
                if str(meta.get("category", "") or "") != old_key and not in_old_dir:
                    continue

                target_path = path_obj
                moved_file = False
                if in_old_dir:
                    target_path = new_dir / path_obj.name
                    if target_path.exists() and target_path.resolve() != path_obj.resolve():
                        stem, suffix = target_path.stem, target_path.suffix
                        counter = 1
                        while target_path.exists():
                            target_path = new_dir / f"{stem}_legacy{counter}{suffix}"
                            counter += 1
                    if path_obj.is_file() and target_path != path_obj:
                        try:
                            await asyncio.to_thread(shutil.move, str(path_obj), str(target_path))
                            moved_file = True
                        except OSError as exc:
                            logger.warning(f"旧分类图片迁移失败 {path_obj}: {exc}")
                            target_path = path_obj

                updates = {"category": new_key}
                if db:
                    if str(target_path) != str(path_obj) and moved_file:
                        if not await db.move_path(str(path_obj), str(target_path), new_key, updates):
                            await asyncio.to_thread(shutil.move, str(target_path), str(path_obj))
                            await db.update_path(str(path_obj), updates)
                    else:
                        await db.update_path(str(path_obj), updates)

            if old_dir.is_dir():
                for child in list(old_dir.iterdir()):
                    if not child.is_file() or child.suffix.lower() not in image_exts:
                        continue
                    target = new_dir / child.name
                    if target.exists():
                        stem, suffix = target.stem, target.suffix
                        counter = 1
                        while target.exists():
                            target = new_dir / f"{stem}_legacy{counter}{suffix}"
                            counter += 1
                    try:
                        await asyncio.to_thread(shutil.move, str(child), str(target))
                    except OSError as exc:
                        logger.warning(f"孤立旧分类图片迁移失败 {child}: {exc}")

            if db:
                pending_rows, _, _ = db.get_pending_paginated(page=1, page_size=100000)
                for row in pending_rows:
                    if str(row.get("category", "") or "") == old_key:
                        await db.update_pending(int(row["id"]), {"category": new_key})

            try:
                if old_dir.is_dir() and not any(old_dir.iterdir()):
                    old_dir.rmdir()
            except OSError as exc:
                logger.debug(f"旧分类目录清理跳过 {old_dir}: {exc}")

        logger.info(
            "旧分类兼容迁移完成: "
            + ", ".join(f"{old}->{new}" for old, new in mapping.items())
        )

    def _precheck_image_file(self, file_path: str) -> tuple[bool, str]:
        """轻量校验图片，避免明显无效文件进入 VLM 流水线。"""
        path = Path(file_path)
        if not path.exists():
            return False, f"图片文件不存在: {file_path}"
        if not path.is_file():
            return False, f"路径不是文件: {file_path}"
        if path.suffix.lower() not in PluginAPI.ALLOWED_IMAGE_EXTS:
            return False, f"不支持的图片类型: {path.suffix or '无扩展名'}"
        try:
            size = path.stat().st_size
        except OSError as e:
            return False, f"无法读取图片文件: {e}"
        if size <= 0:
            return False, "图片文件为空"
        if size > 25 * 1024 * 1024:
            return False, "图片文件过大，超过 25MB"
        try:
            with Image.open(path) as img:
                img.verify()
        except Exception as e:
            return False, f"图片格式校验失败: {e}"
        return True, ""

    def get_event_target(self, event: AstrMessageEvent) -> tuple[str, str]:
        if self.plugin_config is None:
            return "", ""
        try:
            return self.plugin_config.get_event_target(event)
        except Exception:
            return "", ""

    def _is_action_enabled_for_event(self, action: str, event: AstrMessageEvent) -> bool:
        """检查指定操作是否在当前事件中启用。"""
        if self.plugin_config is None:
            return True
        try:
            return bool(self.plugin_config.is_action_allowed(action, event))
        except Exception:
            return True

    def is_send_enabled_for_event(self, event: AstrMessageEvent) -> bool:
        return self._is_action_enabled_for_event("send", event)

    def is_steal_enabled_for_event(self, event: AstrMessageEvent) -> bool:
        return self._is_action_enabled_for_event("steal", event)

    def begin_force_capture(self, event: AstrMessageEvent, seconds: int) -> None:
        """委托给 EventHandler。"""
        event_handler = self._get_event_handler(
            log_message="event_handler 未初始化，无法进入强制接收模式"
        )
        if event_handler is None:
            return
        event_handler.begin_force_capture(event, seconds)

    def get_force_capture_entry(self, event: AstrMessageEvent) -> dict[str, object] | None:
        """委托给 EventHandler。"""
        event_handler = self._get_event_handler(
            log_message="event_handler 未初始化，无法获取强制接收状态",
            log_level="debug",
        )
        if event_handler is None:
            return None
        return event_handler.get_force_capture_entry(event)

    def consume_force_capture(self, event: AstrMessageEvent) -> None:
        """委托给 EventHandler。"""
        event_handler = self._get_event_handler(
            log_message="event_handler 未初始化，无法消费强制接收状态",
            log_level="debug",
        )
        if event_handler is None:
            return
        event_handler.consume_force_capture(event)

    def _apply_plugin_config_updates(self, config_dict: dict) -> bool:
        """持久化已知配置项并同步运行时权重。"""
        if not self.plugin_config.update_config(config_dict):
            return False
        self._sync_similarity_weights()
        return True

    def _sync_similarity_weights(self) -> None:
        """把文字距离融合权重同步到 text_similarity 模块（魔法数字 → 配置项）。"""
        try:
            from .core.search import text_similarity

            cfg = self.plugin_config
            preset = cfg.SIM_WEIGHT_PRESETS.get(
                getattr(cfg, "sim_weight_preset", "balanced"), cfg.SIM_WEIGHT_PRESETS["balanced"]
            )
            text_similarity.configure_similarity(
                weights={
                    "ngram": preset["ngram"],
                    "cosine": preset["cosine"],
                    "substring": preset["substring"],
                    "char": preset["char"],
                    "edit": preset["edit"],
                },
                negation_penalty=preset["negation"],
            )
        except Exception as e:
            logger.warning(f"[Config] 同步相似度权重失败: {e}")

    def _sync_image_processor_from_runtime(self) -> None:
        cfg = self.plugin_config
        final_prompts = cfg.get_prompts(
            {
                "EMOJI_CLASSIFICATION_PROMPT": getattr(self, "EMOJI_CLASSIFICATION_PROMPT", None),
                "EMOJI_CLASSIFICATION_WITH_FILTER_PROMPT": getattr(
                    self, "EMOJI_CLASSIFICATION_WITH_FILTER_PROMPT", None
                ),
            }
        )
        self.image_processor_service.update_config(
            categories=list(cfg.categories or []) or list(cfg.DEFAULT_CATEGORIES),
            content_filtration=cfg.content_filtration,
            vision_provider_id=self._load_vision_provider_id(),
            emoji_classification_prompt=final_prompts.get("emoji_classification_prompt"),
            emoji_classification_with_filter_prompt=final_prompts.get(
                "emoji_classification_with_filter_prompt"
            ),
        )

    def update_config(self, config_dict: dict) -> bool:
        """从配置字典更新插件配置。"""
        if not config_dict:
            return False
        try:
            if self.plugin_config is None or not self._apply_plugin_config_updates(config_dict):
                return False
            self._sync_image_processor_from_runtime()
            try:
                cats = list(self.plugin_config.categories or []) or list(
                    self.plugin_config.DEFAULT_CATEGORIES
                )
                self.plugin_config.ensure_category_dirs(cats)
            except Exception as e:
                logger.warning(f"[Config] 创建分类目录失败: {e}")
            logger.debug("[Config] 配置已保存，后续处理将使用新配置")
            return True
        except Exception as e:
            logger.error(f"更新配置失败: {e}")
            return False

    @filter.command_group("meme")
    def meme(self):
        """表情包管理指令，功能面板入口：/meme menu"""
        pass

    @filter.permission_type(PermissionType.ADMIN)
    @meme.command("on")
    async def meme_on(self, event: AstrMessageEvent):
        """开启表情包偷取功能，自动收集群聊中的表情包。"""
        async for result in self.command_handler.meme_on(event):
            yield result

    @filter.permission_type(PermissionType.ADMIN)
    @meme.command("off")
    async def meme_off(self, event: AstrMessageEvent):
        """关闭表情包偷取功能，停止收集新表情包。"""
        async for result in self.command_handler.meme_off(event):
            yield result

    @filter.permission_type(PermissionType.ADMIN)
    @meme.command("auto_on")
    async def auto_on(self, event: AstrMessageEvent):
        """开启自动发送表情包，聊天时根据情绪自动发送。"""
        async for result in self.command_handler.auto_on(event):
            yield result

    @filter.permission_type(PermissionType.ADMIN)
    @meme.command("auto_off")
    async def auto_off(self, event: AstrMessageEvent):
        """关闭自动发送表情包。"""
        async for result in self.command_handler.auto_off(event):
            yield result

    @filter.permission_type(PermissionType.ADMIN)
    @meme.command("group")
    async def group_filter(
        self,
        event: AstrMessageEvent,
        scope: str = "",
        list_name: str = "",
        action: str = "",
        target: str = "",
        target_id: str = "",
    ):
        """管理发送与收集目标名单。用法: /meme group <send|steal> <wl|bl> <add|del|clear|show> [目标]"""
        async for result in self.target_commands.group_filter(
            event, scope, list_name, action, target, target_id
        ):
            yield result

    @filter.permission_type(PermissionType.ADMIN)
    @meme.command("review")
    async def review(self, event: AstrMessageEvent):
        """打开 QQ 官机待审图片面板。"""
        from .core.commands.qq_review import review
        event.stop_event()
        await review(self.menu_commands, event)

    @filter.permission_type(PermissionType.ADMIN)
    @meme.command("sync_qq_fav")
    async def sync_qq_fav(self, event: AstrMessageEvent, count: int = 500):
        """同步当前机器人 QQ 收藏至待审核池。"""
        from .core.commands.qq_import import import_qq
        yield event.plain_result(await import_qq(self, event, "qq_fav", count))

    @filter.permission_type(PermissionType.ADMIN)
    @meme.command("harvest")
    async def harvest(self, event: AstrMessageEvent, count: int = 100):
        """从本群最近消息中收录表情，最多扫描 500 条。"""
        from .core.commands.qq_import import import_qq
        yield event.plain_result(await import_qq(self, event, "history", count))

    @filter.permission_type(PermissionType.ADMIN)
    @meme.command("album")
    async def album(self, event: AstrMessageEvent, album_id: str = ""):
        """列出本群相册或从指定相册收录图片。"""
        from .core.commands.qq_import import import_qq
        yield event.plain_result(await import_qq(self, event, "album", resource=album_id))

    @filter.permission_type(PermissionType.ADMIN)
    @meme.command("essence")
    async def essence(self, event: AstrMessageEvent):
        """从本群精华消息收录图片。"""
        from .core.commands.qq_import import import_qq
        yield event.plain_result(await import_qq(self, event, "essence", 50))

    @filter.permission_type(PermissionType.ADMIN)
    @meme.command("偷")
    async def capture(self, event: AstrMessageEvent):
        """进入强制接收模式，30秒内发送的图片将直接入库。"""
        from .core.platforms.registry import message_parts
        from astrbot.api.message_components import Image
        parts = message_parts(event, quoted=True)
        forward = next((part for part in parts if type(part).__name__ == "Forward"), None)
        if forward:
            from .core.commands.qq_import import import_qq
            yield event.plain_result(await import_qq(self, event, "forward", 50, forward.id))
            return
        images = [part for part in parts if isinstance(part, Image)]
        if images:
            event.stop_event()
            await self.event_handler._handle_force_capture(event, self, images, [])
            return
        async for result in self.command_handler.capture(event):
            yield result

    @filter.permission_type(PermissionType.ADMIN)
    @meme.command("natural_analysis")
    async def toggle_natural_analysis(self, event: AstrMessageEvent, action: str = ""):
        """切换情绪识别模式。用法: /meme natural_analysis <on|off>"""
        async for result in self.command_handler.toggle_natural_analysis(event, action):
            yield result

    @meme.command("emotion_stats")
    async def emotion_analysis_stats(self, event: AstrMessageEvent):
        """查看情绪分析统计信息和当前模式。"""
        async for result in self.command_handler.emotion_analysis_stats(event):
            yield result

    @filter.permission_type(PermissionType.ADMIN)
    @meme.command("clear_emotion_cache")
    async def clear_emotion_cache(self, event: AstrMessageEvent):
        """清空情绪分析缓存，释放内存。"""
        async for result in self.command_handler.clear_emotion_cache(event):
            yield result

    @meme.command("status")
    async def status(self, event: AstrMessageEvent):
        """查看插件运行状态和表情包统计信息。"""
        async for result in self.command_handler.status(event):
            yield result

    @filter.permission_type(PermissionType.ADMIN)
    @meme.command("tag_stats")
    async def tag_stats(self, event: AstrMessageEvent, limit: str = ""):
        """标签/场景统计：高频标签、低频噪声标签、零标签条目（打标质量体检）。用法: /meme tag_stats [N]"""
        async for result in self.command_handler.tag_stats(event, limit):
            yield result

    @filter.permission_type(PermissionType.ADMIN)
    @meme.command("clean", priority=-100)
    async def clean(self, event: AstrMessageEvent, mode: str = ""):
        """清理原始图片缓存（不影响已分类的表情包）。"""
        async for result in self.command_handler.clean(event, mode):
            yield result

    @filter.permission_type(PermissionType.ADMIN)
    @meme.command("capacity")
    async def enforce_capacity(self, event: AstrMessageEvent):
        """立即执行容量控制，清理超出上限的旧表情包。"""
        async for result in self.command_handler.enforce_capacity(event):
            yield result

    @filter.permission_type(PermissionType.ADMIN)
    @meme.command("list")
    async def list_images(
        self,
        event: AstrMessageEvent,
        category: str = "",
        limit: str = "10",
        page: str = "1",
        mode: str = "",
    ):
        """列出已收集的表情包。用法: /meme list [分类] [每页数量] [页码]"""
        if category == "card":
            mode, category = "card", ""
        async for result in self.image_commands.list_images(event, category, limit, page, mode):
            yield result

    @filter.on_platform_loaded()
    async def register_menu_interactions(self):
        """在 QQ 客户端连接前注册面板互动事件。"""
        self.menu_commands.interactions.register()

    @meme.command("menu", alias={"help"})
    async def menu_panel(self, event: AstrMessageEvent, section: str = "overview"):
        """查看功能面板。用法: /meme menu [overview|settings|maintenance]"""
        await self.menu_commands.show_panel(event, section)
        event.stop_event()

    @meme.command("random")
    async def random_menu_image(self, event: AstrMessageEvent, token: str = ""):
        """随机试发当前会话可用的表情。用法: /meme random"""
        await self.menu_commands.random_image(event, token)
        event.stop_event()

    @meme.command("close")
    async def close_menu(self, event: AstrMessageEvent, token: str = ""):
        """使当前面板按钮失效。用法: /meme close <面板码>"""
        await self.menu_commands.dismiss(event, token)
        event.stop_event()

    @filter.permission_type(PermissionType.ADMIN)
    @meme.command("delete")
    async def delete_image(self, event: AstrMessageEvent, identifier: str = ""):
        """删除指定表情包。用法: /meme delete <序号|文件名>"""
        async for result in self.image_commands.delete_image(event, identifier):
            yield result

    @filter.permission_type(PermissionType.ADMIN)
    @meme.command("blacklist")
    async def blacklist_image(self, event: AstrMessageEvent, identifier: str = ""):
        """拉黑指定表情包。用法: /meme blacklist <序号|文件名>"""
        async for result in self.image_commands.blacklist_image(event, identifier):
            yield result

    @filter.permission_type(PermissionType.ADMIN)
    @meme.command("scope")
    async def set_image_scope(
        self, event: AstrMessageEvent, identifier: str = "", scope_mode: str = ""
    ):
        """设置表情包作用域。用法: /meme scope <序号|文件名> <public|local>"""
        async for result in self.image_commands.set_image_scope(event, identifier, scope_mode):
            yield result

    @filter.permission_type(PermissionType.ADMIN)
    @meme.command("rebuild_index")
    async def rebuild_index(self, event: AstrMessageEvent):
        """重建表情包索引，用于修复索引异常或版本迁移。"""
        async for result in self.index_commands.rebuild_index(event):
            yield result

    @filter.llm_tool(name=SEARCH_MEME_TOOL_NAME)
    async def search_meme(self, event: AstrMessageEvent, query: str, reply: str = "", character: str = ""):
        """搜索表情包并返回编号、图上文字、角色和适合回应的场景。

        聊天中想表达情绪、接梗或自然回应时可主动使用。
        表情可单独回应，也可配合文字；按语境和交流节奏使用。
        核对候选与回复立场，合适时调用 send_meme(emoji_id=编号)。编号仅本次搜索有效。
        候选不合适可补充台词重搜或用文字回复。通过 search_meme 选图，再用 send_meme 发送候选编号。

        Args:
            query(string): 想表达的台词、语气或使用场景，支持自然句，例如“安慰刚加班的朋友”。
            reply(string): 可选，准备说的文字；单独用表情回应时可留空。
            character(string): 可选，指定角色键或显示名；只在该角色中找图。

        """
        async for result in self._search_meme_impl(event, query, reply, character):
            yield result

    @filter.llm_tool(name=SEND_MEME_TOOL_NAME)
    async def send_meme(self, event: AstrMessageEvent, emoji_id: int):
        """按本次 search_meme 返回的候选编号发送表情包。

        选择原则：核对图上文字和适用场景，保持与当前回复的立场一致；候选不合适时可以不发送。

        Args:
            emoji_id(number): 表情包编号（从 search_meme 返回的候选列表中选择）

        """
        async for result in self._send_meme_impl(event, emoji_id):
            yield result

    @filter.llm_tool(name="steal_meme")
    async def steal_sticker(self, event: AstrMessageEvent, image_ref: str):
        """偷取图片入库。VLM 视觉模型会自动分析图片，打上分类、标签、描述和场景。

        使用时机：
        - 用户说"偷一下"/"收了这张图"时直接调用本工具。
        - 你看到当前消息里有适合作为表情包的图片时，也可以调用本工具补充素材库。

        注意：
        - image_ref 必须从当前消息中已有的图片 URL 或文件路径中选择，必填。
        - 工具返回的 VLM 分析结果可用于向用户说明偷到了什么。
        - 当插件的表情包偷取总开关关闭，或当前会话被偷取黑白名单禁用时，本工具会拒绝入库。

        Args:
            image_ref(string): 图片 URL 或文件路径，从当前消息已有的 Image URL 中选择。
        """
        async for result in self._steal_sticker_impl(event, image_ref):
            yield result

    @filter.event_message_type(EventMessageType.ALL)
    @filter.platform_adapter_type(PlatformAdapterType.ALL)
    async def on_message(self, event: AstrMessageEvent):
        """消息监听：偷取消息中的图片并分类存储。"""
        if getattr(self.plugin_config, "enable_reaction_feedback", False):
            from .core.platforms.feedback import receive
            try:
                await receive(self, event)
                if event.is_stopped():
                    return
            except Exception as exc:
                logger.warning(f"表情反馈处理失败: {exc}")
        # 通知、机器人自身消息及本轮消息重放不会打断待发表情。
        if self._emoji_sender_engine.is_new_message_turn(event):
            if self.plugin_config.auto_meme_cancel_on_new_message:
                self._emoji_sender_engine.cancel_pending_auto_emoji(event)
            self._emoji_sender_engine.reset_turn_state(event)
        event_handler = self._get_event_handler(
            log_message="[Stealer] event_handler 未初始化，跳过消息处理",
            log_level="debug",
        )
        if event_handler is None:
            return
        try:
            await event_handler.on_message(event)
        except Exception as e:
            logger.error(f"[Stealer] 处理消息时发生错误: {e}", exc_info=True)

    @filter.on_llm_tool_respond()
    async def _track_external_image_delivery(
        self,
        event: AstrMessageEvent,
        tool,
        tool_args: dict | None,
        tool_result,
    ) -> None:
        """记录 LLM 通过 AstrBot 通用消息工具发送的图片，避免同轮再被动发表情。"""
        if str(getattr(tool, "name", "") or "") != "send_message_to_user":
            return
        result_contents = getattr(tool_result, "content", None)
        if not isinstance(result_contents, list) or not any(
            "Message sent to session" in str(getattr(item, "text", "") or "")
            for item in result_contents
        ):
            return
        messages = tool_args.get("messages") if isinstance(tool_args, dict) else None
        if not isinstance(messages, list):
            return
        sent_image = any(
            isinstance(item, dict)
            and str(item.get("type", "") or "").strip().lower() == "image"
            for item in messages
        )
        if not sent_image:
            return
        if getattr(event, "_has_send_oper", False):
            self._emoji_sender_engine.emoji_turn_state(event).mark_active_sent()
        selector = getattr(self, "meme_selector", None)
        if selector is None:
            return
        for item in messages:
            if not isinstance(item, dict) or str(item.get("type", "")).lower() != "image":
                continue
            image_path = str(item.get("path", "") or "").strip()
            if not image_path:
                continue
            try:
                await selector.record_emoji_usage(
                    image_path, trigger="generic_tool"
                )
            except Exception as exc:
                logger.warning(f"[Stealer] 通用消息工具的图片计数失败: {exc}")
        logger.debug("[Stealer] LLM 已通过通用消息工具发送图片，跳过本轮被动表情")

    async def _schedule_passive_emoji_response(
        self,
        event: AstrMessageEvent,
        text: str,
    ) -> bool:
        """Apply the passive-emoji gates and schedule at most one task per turn."""

        normalized_text = str(text or "").strip()
        if not normalized_text or self._emoji_sender_engine.is_command_event(event):
            return False
        turn_state = self._emoji_sender_engine.emoji_turn_state(event)
        if turn_state.should_skip_auto_send():
            return False

        turn_allowed = await self._emoji_sender_engine._resolve_with_log(event)
        if not turn_allowed or self._emoji_sender_engine.should_skip_auto_emoji_by_gate(normalized_text):
            return False
        if not self._emoji_sender_engine.claim_auto_emoji_turn(event):
            return False

        turn_state.set_llm_reply(normalized_text)

        user_message = ""
        try:
            user_message = event.get_message_str() or ""
        except Exception:
            pass
        task = self._safe_create_task(
            self._emoji_sender_engine.async_analyze_and_send_emoji(
                event,
                normalized_text,
                [],
                user_message=user_message,
            ),
            name="emoji_analyze_passive",
        )
        self._emoji_sender_engine.schedule_auto_emoji_task(event, task)
        return True

    @staticmethod
    def _response_chain_has_image(response: Any) -> bool:
        chain = getattr(response, "result_chain", None)
        components = getattr(chain, "chain", chain if isinstance(chain, list) else [])
        return any(isinstance(component, MessageImage) for component in components or [])

    @filter.on_llm_response()
    async def _prepare_emoji_after_llm(self, event: AstrMessageEvent, response: Any):
        """Capture final LLM text before the streaming result is decorated.

        AstrBot skips ``on_decorating_result`` while a result is still a
        streaming result.  The LLM response hook runs after the agent has its
        final response and gives passive emoji scheduling a stable entry point.
        """

        role = str(getattr(response, "role", "assistant") or "assistant").lower()
        if self._emoji_sender_engine.is_command_event(event) or role not in {"", "assistant"}:
            self._emoji_sender_engine.invalidate_auto_emoji_source(event)
            return False
        if getattr(response, "tools_call_args", None):
            return False
        if self._response_chain_has_image(response):
            return False
        text = str(getattr(response, "completion_text", "") or "").strip()
        if not text:
            return False
        return await self._schedule_passive_emoji_response(event, text)

    @filter.on_decorating_result(priority=100)
    async def _prepare_emoji_response(self, event: AstrMessageEvent):
        """LLM 回复完成后异步发送表情包（不阻塞回复）。"""
        result = event.get_result()
        if result is None:
            return False
        if (self._emoji_sender_engine.is_command_event(event)
                or not self._emoji_sender_engine.is_llm_reply_result(result)):
            self._emoji_sender_engine.invalidate_auto_emoji_source(event)
            return False
        if any(isinstance(comp, MessageImage) for comp in getattr(result, "chain", [])):
            return False
        text = result.get_plain_text() or ""
        return await self._schedule_passive_emoji_response(event, text)

    async def initialize(self):
        """初始化插件运行时资源。

        加载情绪映射和提示词等运行时需要的资源。
        __init__ 仅做属性赋值，IO/目录/密码等操作统一在此执行。
        """
        await super().initialize()
        self.menu_commands.interactions.register()
        try:
            self._validate_config()
            if (
                self._get_event_handler(
                    log_message="[Stealer] event_handler 未初始化，插件无法启动",
                    log_level="error",
                )
                is None
            ):
                raise RuntimeError("event_handler 未初始化")
            self.plugin_config.ensure_base_dirs()
            await self._migrate_legacy_category_storage()
            self.plugin_config.ensure_category_dirs(
                list(self.plugin_config.categories or []) or list(
                    self.plugin_config.DEFAULT_CATEGORIES
                )
            )
            await self.source_service.initialize()
            await self.image_processor_service._auto_migrate_categories()
            self._auto_merge_existing_categories()
            try:
                plugin_dir = Path(__file__).parent
                prompts_path = plugin_dir / "prompts.json"
                if prompts_path.exists():
                    if aiofiles:
                        async with aiofiles.open(prompts_path, encoding="utf-8-sig") as f:
                            content = await f.read()
                        content = content.lstrip("\ufeff")
                        prompts = json.loads(content)
                    else:
                        with open(prompts_path, encoding="utf-8-sig") as f:
                            prompts = json.loads(f.read().lstrip("\ufeff"))
                    self._apply_prompts(prompts)
            except Exception as e:
                logger.error(f"初始化提示词失败: {e}")
            await self.index_manager.load_index()
            await self.index_manager.migrate_blacklist()
            await self.maintenance.run_startup_cleanup()
            self._sync_image_processor_from_runtime()
            self._sync_similarity_weights()  # 启动时把持久化的文字距离权重同步到 text_similarity 模块
            self.maintenance.start_periodic_tasks()
            # 历史导入/上传记录可能没有感知哈希，补齐后视觉去重才能覆盖它们。
            self.task_scheduler.create_task(
                "phash_backfill", self.image_processor_service.backfill_missing_phash()
            )
            await self.event_handler.start_background_workers()
            from .core.processing.pending_analysis_worker import PendingAnalysisWorker
            self.pending_analysis_worker = PendingAnalysisWorker(self)
            await self.pending_analysis_worker.start()

            # 初始化嵌入向量服务 + 回填旧数据（仅在开启嵌入检索时）。
            # 冷启动阶段 Provider 尚未实例化，由 on_astrbot_loaded 接管调度。
            self._schedule_embedding_initialization()

            logger.info("[Stealer] 插件初始化完成")
            self.index_manager.start_search_worker()
        except Exception as e:
            logger.error(f"初始化插件失败: {e}")
            raise

    def _schedule_embedding_initialization(self, *, core_loaded: bool = False) -> None:
        """Provider 就绪后调度嵌入服务初始化与旧数据回填。"""
        if not self.plugin_config.enable_embedding_search:
            return
        try:
            embedding_service = self.meme_selector.embedding_service
            if embedding_service is None:
                return
            if core_loaded:
                embedding_service.mark_providers_loaded()
            # 初始化会探测真实输出维度，并把存量表情包排入持久化刷新队列。
            if embedding_service.providers_loaded():
                self.task_scheduler.create_task(
                    'embedding_initialize', embedding_service.initialize(),
                )
        except Exception as e:
            logger.warning(f"[Embedding] 初始化失败: {e}")

    @filter.on_astrbot_loaded()
    async def _initialize_embedding_after_core_loaded(self):
        """核心加载完成（Provider 已实例化）后初始化嵌入检索。"""
        self._schedule_embedding_initialization(core_loaded=True)

    async def terminate(self):
        """插件销毁生命周期钩子。"""
        if self._terminated:
            return
        self._terminated = True
        await self.menu_commands.aclose()
        await self.batch_reanalysis.close()
        await self.index_manager.stop_search_worker()
        try:
            await self.task_scheduler.cancel_task("raw_cleanup_loop")
            await self.task_scheduler.cancel_task("capacity_control_loop")
        except Exception:
            pass
        if self.source_service:
            try:
                await self.source_service.close()
            except Exception:
                pass
        if self.task_scheduler:
            try:
                await self.task_scheduler.cleanup()
            except Exception:
                pass
        # 关闭嵌入向量服务
        try:
            embedding_service = self.meme_selector.embedding_service
            if embedding_service is not None:
                await embedding_service.close()
        except Exception:
            pass

        if self.image_processor_service:
            try:
                self.image_processor_service.cleanup()
                self.image_render_service.cleanup()
            except Exception:
                pass
        if self.command_handler:
            try:
                self.command_handler.cleanup()
            except Exception:
                pass
        if self.event_handler:
            try:
                await self.event_handler.stop_background_workers()
            except Exception:
                pass
            try:
                await self.event_handler.cleanup_async()
            except Exception:
                pass
            try:
                self.event_handler.cleanup()
            except Exception:
                pass
        if getattr(self, "db_service", None):
            self.db_service.close()
        await super().terminate()
        logger.info("[Stealer] 插件资源清理完成")
