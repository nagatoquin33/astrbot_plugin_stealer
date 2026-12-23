"""Telegram 贴纸投递及群话题路由。"""
import os
from astrbot.api import logger
from .base import PlatformBackend, DeliveryReceipt


class TelegramBackend(PlatformBackend):
    name = "telegram"

    async def send_emoji(self, event, asset, *, reply_to_trigger=False):
        emoji_path = asset["path"]
        client = getattr(event, "client", None)
        if client is None or not hasattr(client, "send_sticker"):
            return None

        if not emoji_path or not os.path.exists(emoji_path):
            return None

        chat_id = ""
        try:
            chat_id = str(event.get_group_id() or "").strip()
        except Exception:
            chat_id = ""
        if not chat_id:
            try:
                chat_id = str(event.get_sender_id() or "").strip()
            except Exception:
                chat_id = ""
        if not chat_id:
            return None

        message_thread_id = None
        if "#" in chat_id:
            chat_id, thread_part = chat_id.split("#", 1)
            thread_part = str(thread_part or "").strip()
            if thread_part:
                try:
                    message_thread_id = int(thread_part)
                except Exception:
                    message_thread_id = thread_part

        payload = {"chat_id": chat_id, "sticker": emoji_path}
        if message_thread_id is not None:
            payload["message_thread_id"] = message_thread_id

        try:
            await client.send_sticker(**payload)
            logger.debug(f"[Stealer] Telegram 已按贴纸发送: {emoji_path}")
            return DeliveryReceipt("telegram_sticker")
        except Exception as e:
            logger.debug(f"[Stealer] Telegram 贴纸发送失败，将回退图片发送: {e}")
            return None
