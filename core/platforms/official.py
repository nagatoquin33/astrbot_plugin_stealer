"""QQ 官机群聊和私聊的被动富媒体回复。"""
import asyncio
import base64
import hashlib
import io
import time
from collections import OrderedDict
from pathlib import Path

from aiohttp import ClientConnectionError, ClientPayloadError
from PIL import Image

from .base import DeliveryReceipt, PlatformBackend
from ..events.emoji_delivery import EmojiDeliveryUncertain


def media_bytes(path):
    """尽量保留动图的总时长，逐级抽帧并缩小尺寸。"""
    path = Path(path)
    limit = 3 * 1024 * 1024
    if path.stat().st_size <= limit:
        return path.read_bytes()
    with Image.open(path) as image:
        count = getattr(image, "n_frames", 1)
        for size, maximum in ((640, 36), (448, 20), (320, 12)):
            step = (count + maximum - 1) // maximum
            frames, durations = [], []
            for i in range(0, count, step):
                image.seek(i)
                frame = image.convert("RGBA")
                frame.thumbnail((size, size))
                frames.append(frame)
                durations.append(int(image.info.get("duration") or 100) * min(step, count - i))
            output = io.BytesIO()
            if count > 1:
                frames[0].save(output, "GIF", save_all=True, append_images=frames[1:],
                               duration=durations, loop=0, disposal=2)
            else:
                frames[0].save(output, "PNG")
            if output.tell() <= limit:
                return output.getvalue()
    raise ValueError("图片压缩后仍超限")


class QQOfficialBackend(PlatformBackend):
    name = "qq_official"

    def __init__(self):
        self.ledger = OrderedDict()
        self.compressed = OrderedDict()

    @staticmethod
    def callback_id(event):
        http = getattr(getattr(event.bot, "api", None), "_http", None)
        return getattr(http, "event_id", None)

    def sequence(self, event, mid, group, user, *, retry=False):
        callback = self.callback_id(event)
        key = ("group" if group else "c2c", group or user, "event" if callback else "msg", callback or mid)
        now = time.time()
        created = now if callback else getattr(event.message_obj, "timestamp", None) or now
        start, used, seq = self.ledger.get(key, (created, 0, 0))
        if now - start >= 3600 or (not retry and used >= (5 if group else 4)):
            raise RuntimeError("本条消息被动回复窗口或额度已用尽")
        # 同一条回复遇到明确的素材失效时，只递增请求序号。
        self.ledger[key] = (start, used + int(not retry), seq + 1)
        self.ledger.move_to_end(key)
        if len(self.ledger) > 4096:
            self.ledger.popitem(last=False)
        return seq + 1

    async def send_reaction(self, event, emoji_hint):
        raw = event.message_obj.raw_message
        if not getattr(raw, "channel_id", None):
            return False
        await event.bot.api.put_reaction(channel_id=raw.channel_id, message_id=raw.id,
                                         emoji_type=1, emoji_id=str(emoji_hint))
        return True

    async def send_emoji(self, event, asset, *, reply_to_trigger=False):
        raw = event.message_obj.raw_message
        group = getattr(raw, "group_openid", None)
        user = getattr(getattr(raw, "author", None), "user_openid", None)
        if not (group or user) or not hasattr(event, "upload_group_and_c2c_image"):
            return None
        mid = getattr(event.message_obj, "message_id", None) or getattr(raw, "id", None)
        callback = self.callback_id(event)
        if not mid and not callback:
            raise RuntimeError("缺少被动回复凭据")
        target = {"group_openid": group} if group else {"openid": user}
        key = f"{event.get_self_id()}:{'group' if group else 'c2c'}:{group or user}"
        db, path = asset["db"], asset["path"]
        use_cache = asset["cache"]
        stat = await asyncio.to_thread(Path(path).stat)
        cache_key = (path, stat.st_mtime_ns, stat.st_size)
        data = self.compressed.get(cache_key)
        if data is None:
            data = await asyncio.to_thread(media_bytes, path)
            if stat.st_size > 3 * 1024 * 1024:
                self.compressed[cache_key] = data
                if len(self.compressed) > 4:
                    self.compressed.popitem(last=False)
        digest = hashlib.sha256(data).hexdigest()
        cached = await asyncio.to_thread(db.cached_media, key, digest) if use_cache else None
        post = event.bot.api.post_group_message if group else event.post_c2c_message
        for attempt in range(2):
            seq = self.sequence(event, mid, group, user, retry=bool(attempt))
            if not cached:
                encoded = await asyncio.to_thread(base64.b64encode, data)
                media = await event.upload_group_and_c2c_image(encoded.decode(), event.IMAGE_FILE_TYPE, **target)
                if not media or not media.get("file_info"):
                    raise RuntimeError("官机图片上传未返回 file_info")
                info = media["file_info"]
                ttl = int(media.get("ttl") or 0)
                if use_cache and ttl > 60:
                    await asyncio.to_thread(db.cache_media, key, digest, info, ttl)
            else:
                info = cached
            payload = dict(target, msg_type=7, media={"file_info": info}, msg_seq=seq)
            payload.update({"event_id": callback} if callback else {"msg_id": mid})
            if reply_to_trigger and group:
                ref = event._extract_self_ref_idx(raw)
                if ref:
                    payload["message_reference"] = {"message_id": ref}
            try:
                result = await post(**payload)
            except (TimeoutError, ConnectionError, ClientConnectionError, ClientPayloadError) as exc:
                raise EmojiDeliveryUncertain("QQ 官机发送回执未确认，停止补发") from exc
            except Exception as exc:
                reason = str(exc).lower()
                if cached and not attempt and any(k in reason for k in ("file_info", "fileinfo", "素材过期")):
                    await asyncio.to_thread(db.cache_media, key, digest, "", 0)
                    cached = None
                    continue
                raise
            if not result:
                raise EmojiDeliveryUncertain("官机未返回发送回执")
            return DeliveryReceipt("qq_media", str(result.get("id", "")) if isinstance(result, dict) else "")
