"""仅处理当前账号、当前会话最近成功发送的表情。"""
import asyncio
from collections import OrderedDict
from pathlib import Path

from ..events.event_context import get_event_session_key
from .registry import backend_for


def key(event, mid):
    return str(event.get_self_id()), get_event_session_key(event), str(mid)


def remember(plugin, event, mid, path):
    if not hasattr(plugin, "_sent_memes"):
        plugin._sent_memes = OrderedDict()
    recent = plugin._sent_memes
    recent[key(event, mid)] = path
    if len(recent) > 300:
        recent.popitem(last=False)


async def receive(plugin, event):
    recent = getattr(plugin, "_sent_memes", None)
    raw = getattr(event.message_obj, "raw_message", None)
    if not recent or not isinstance(raw, dict) or event.get_platform_name() != "aiocqhttp":
        return
    command = ""
    if raw.get("notice_type") == "group_msg_emoji_like":
        if raw.get("sub_type") == "remove":
            return
        mid = raw.get("message_id")
        if key(event, mid) not in recent:
            return
        items = raw.get("likes") or []
        if not items:
            backend = backend_for(event)
            if not (await backend.detect_capabilities(event)).custom_face:
                return
            summary = await backend.action(event, "get_msg_emoji_likes", message_id=int(mid))
            actor = str(event.get_sender_id())
            items = [item for item in summary if any(str(u.get("user_id")) == actor
                                                     for u in item.get("users", []))]
        likes = {str(item.get("emoji_id")) for item in items}
        if likes & {"128078", "128169", "77"}:
            if not event.is_admin():
                return
            command = "撤回"
        elif not likes & {"128077", "128514", "10084", "76", "66"}:
            return
    else:
        command = str(event.message_str or "").strip()
        if command not in {"撤回", "拉黑"} or not event.is_admin():
            return
        mid = next((p.id for p in event.get_messages() if type(p).__name__ == "Reply"), None)
    identifier = key(event, mid)
    path = recent.get(identifier)
    if not path:
        return
    if command and raw.get("notice_type") != "group_msg_emoji_like":
        event.stop_event()
    db = plugin.db_service
    await asyncio.to_thread(db.add_feedback, path, -1 if command else 1)
    if command:
        await backend_for(event).recall_message(event, mid)
        recent.pop(identifier, None)
        if command == "拉黑":
            async for result in plugin.image_commands.blacklist_image(event, Path(path).name):
                await event.send(result)
