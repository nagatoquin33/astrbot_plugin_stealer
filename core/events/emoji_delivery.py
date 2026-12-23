"""平台相关的表情包投递优化。"""

import os
import asyncio
from typing import Any

from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent, MessageChain
from astrbot.api.message_components import Image


class EmojiDeliveryUncertain(RuntimeError):
    """平台回执超时，图片可能已经送达。"""


async def send_qq_image_as_sticker(
    event: AstrMessageEvent,
    file_path: str,
    summary: str = "[动画表情]",
    plugin: Any = None,
) -> bool:
    """在 QQ (aiocqhttp) 平台以自定义表情类型发送图片。"""
    if plugin is not None and not plugin.plugin_config.send_meme_as_qq_sticker:
        return False
    try:
        from astrbot.core.platform.sources.aiocqhttp.aiocqhttp_message_event import (
            AiocqhttpMessageEvent,
        )
    except ImportError:
        return False
    if not isinstance(event, AiocqhttpMessageEvent):
        return False
    if not file_path or not os.path.exists(file_path):
        return False

    async def encode():
        file_source: str = file_path
        if plugin and plugin.plugin_config.send_meme_as_gif:
            renderer = getattr(plugin, "image_render_service", None)
            if renderer:
                encoded = await renderer.file_to_gif_base64(file_path)
                if encoded:
                    file_source = f"base64://{encoded}"
        chain = MessageChain([Image(file=file_source)])
        onebot_message = await event._parse_onebot_json(chain)
        onebot_message[0]["data"]["summary"] = summary
        # NapCat: 0 为普通图片，1 为自定义表情；summary 只修改摘要。
        onebot_message[0]["data"]["sub_type"] = 1
        return onebot_message

    try:
        if plugin and callable(getattr(event.bot, "call_action", None)) and hasattr(event, "get_self_id"):
            from ..platforms.registry import backend_for
            backend = backend_for(event)
            if backend.name == "aiocqhttp":
                db = plugin.db_service
                asset = await asyncio.to_thread(db.get_platform_asset, file_path)
                cfg = plugin.plugin_config
                if getattr(cfg, "onebot_dynamic_summary", False):
                    row = (await asyncio.to_thread(db.get_entries, [file_path])).get(file_path, {})
                    text = row.get("overlay_text") or next(iter(row.get("tags") or []), "")
                    if text:
                        summary = f"[{str(text).strip()[:12]}]"
                asset.update(path=file_path, config=cfg, encode=encode, summary=summary)
                receipt = await backend.send_emoji(event, asset, reply_to_trigger=getattr(event, "_stealer_quote", False))
                if receipt is not None:
                    if receipt.message_id and getattr(cfg, "enable_reaction_feedback", False):
                        from ..platforms.feedback import remember
                        remember(plugin, event, receipt.message_id, file_path)
                    return True
        onebot_message = await encode()
    except EmojiDeliveryUncertain:
        raise
    except Exception as exc:
        logger.warning(f"[Stealer] 构建 QQ 表情消息失败，改用通用图片接口发送: {exc}")
        return False

    try:
        await event.bot.send(event.message_obj.raw_message, onebot_message)
    except Exception as exc:
        if isinstance(exc, (TimeoutError, ConnectionError)) or "waitForSelfEcho timeout" in str(exc):
            logger.warning("[Stealer] QQ 表情发送回执超时，发送状态待确认，停止补发")
            raise EmojiDeliveryUncertain("QQ 表情发送状态待确认") from exc
        logger.warning(f"[Stealer] QQ 表情发送失败，改用通用图片接口发送: {exc}")
        return False
    return True
