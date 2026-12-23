"""OneBot 扩展能力按连接和账号探测。"""
import asyncio
import base64
from pathlib import Path
from types import SimpleNamespace

from .base import PlatformBackend, PlatformCapabilities, DeliveryReceipt
from ..events.emoji_delivery import EmojiDeliveryUncertain


def store_fields(data):
    return {"qq_emoji_id": str(data.get("emoji_id") or ""),
            "qq_emoji_package_id": str(data.get("emoji_package_id") or data.get("tab_id") or ""),
            "qq_key": str(data.get("key") or "")}


def target(event):
    group = event.get_group_id()
    value = str(group or event.get_sender_id() or "")
    if not value.isdecimal():
        return {}
    return {"group_id" if group else "user_id": int(value)}


def owner(event):
    value = str(event.get_self_id() or "")
    return value if value.isdecimal() else ""


class OneBotBackend(PlatformBackend):
    name = "aiocqhttp"

    def __init__(self):
        self.versions = {}
        self.unsupported = set()

    async def action(self, event, action, **payload):
        key = (owner(event), action)
        if key in self.unsupported:
            raise NotImplementedError(action)
        try:
            if key[0]:
                payload.setdefault("self_id", int(key[0]))
            result = await event.bot.call_action(action, **payload)
            if isinstance(result, dict) and result.get("status") == "failed":
                raise RuntimeError(result.get("message") or result.get("retcode"))
            return result
        except Exception as exc:
            if any(x in str(exc).lower() for x in ("unsupported", "not supported", "404", "不支持", "unknown action")):
                self.unsupported.add(key)
            raise

    async def detect_capabilities(self, event):
        key = owner(event)
        if key not in self.versions:
            try:
                info = await asyncio.wait_for(self.action(event, "get_version_info"), 3)
            except Exception:
                info = {}
            impl = next((name for name in ("SnowLuma", "NapCat", "LLOneBot", "Lagrange")
                         if name.lower() in str(info).lower()), "unknown")
            self.versions[key] = PlatformCapabilities(self.name, impl, impl == "SnowLuma")
        return self.versions[key]

    async def download_fallback(self, event, media_ref):
        if not media_ref:
            return None
        try:
            info = await self.action(event, "get_image", file=media_ref)
            return SimpleNamespace(url=info.get("url"), file=info.get("file") or info.get("path"))
        except Exception:
            return None

    async def send_reaction(self, event, emoji_hint):
        await self.action(event, "set_msg_emoji_like", message_id=int(event.message_obj.message_id),
                          emoji_id=str(emoji_hint), set=True)
        return True

    async def recall_message(self, event, message_id):
        await self.action(event, "delete_msg", message_id=int(message_id))
        return True

    async def send_emoji(self, event, asset, *, reply_to_trigger=False):
        cfg, path = asset["config"], asset["path"]
        dest = target(event)
        if not dest:
            return None
        api = "send_group_msg" if "group_id" in dest else "send_private_msg"
        reply = str(event.message_obj.message_id) if reply_to_trigger else ""
        prefix = [{"type": "reply", "data": {"id": reply}}] if reply else []
        options = []
        if (getattr(cfg, "onebot_prefer_mface_replay", True)
                and all(asset.get(k) for k in ("qq_emoji_id", "qq_emoji_package_id", "qq_key"))
                and (await self.detect_capabilities(event)).implementation in ("SnowLuma", "NapCat")):
            data = {"emoji_id": asset["qq_emoji_id"], "emoji_package_id": asset["qq_emoji_package_id"],
                    "key": asset.get("qq_key") or "", "summary": asset["summary"]}
            options.append(("mface", api, dict(dest, message=prefix + [{"type": "mface", "data": data}])))
        if asset.get("custom_face_id") and owner(event) and asset.get("custom_face_owner") == owner(event):
            if (await self.detect_capabilities(event)).custom_face:
                args = dict(dest, emoji_id=asset["custom_face_id"])
                if reply:
                    args["reply_to"] = reply
                options.append(("custom_face", "send_custom_face", args))
        mode = getattr(cfg, "onebot_transport_mode", "auto")
        if mode == "file_uri" and not cfg.send_meme_as_gif:
            data = {"file": Path(path).resolve().as_uri(), "sub_type": 1, "summary": asset["summary"]}
            options.append(("file_uri", api, dict(dest, message=prefix + [{"type": "image", "data": data}])))
        options.append(("base64", api, dest))
        for mode, action, args in options:
            if mode == "base64":
                args["message"] = prefix + await asset["encode"]()
            try:
                result = await self.action(event, action, **args)
            except Exception as exc:
                if (isinstance(exc, (TimeoutError, ConnectionError)) or type(exc).__name__ == "NetworkError"
                        or "timeout" in str(exc).lower()):
                    raise EmojiDeliveryUncertain("QQ 发送回执超时") from exc
                if mode == "base64":
                    raise
                continue
            mid = result.get("message_id") if isinstance(result, dict) else None
            return DeliveryReceipt(mode, str(mid or ""))


def _card_image(path, remaining):
    if path.stat().st_size > remaining:
        raise ValueError("转发消息过大")
    data = path.read_bytes()
    return base64.b64encode(data).decode(), len(data)


async def send_cards(event, rows):
    """以合并转发预览原始动图，控制单次消息体大小。"""
    dest = target(event)
    account = owner(event)
    if not dest or not account:
        raise RuntimeError("合并转发缺少有效的 QQ 账号或会话，回退普通列表")
    nodes = []
    size = 0
    for row in rows:
        if not row["file_exists"]:
            continue
        encoded, length = await asyncio.to_thread(_card_image, Path(row["path"]), 20 * 1024 * 1024 - size)
        size += length
        content = [{"type": "text", "data": {"text": f"#{row['index']} {row['category']}"}},
                   {"type": "image", "data": {"file": "base64://" + encoded}}]
        nodes.append({"type": "node", "data": {"name": "表情包", "uin": account, "content": content}})
    if not nodes:
        raise ValueError("暂无可发送图片")
    api = "send_group_forward_msg" if "group_id" in dest else "send_private_forward_msg"
    await event.bot.call_action(api, self_id=int(account), **dest, messages=nodes)
