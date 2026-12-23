"""按 AstrBot 平台标识选择实现。"""
from weakref import WeakKeyDictionary

from ..events.event_context import get_event_platform_name
from .base import PlatformBackend
from .telegram import TelegramBackend

_clients = WeakKeyDictionary()


class LarkBackend(PlatformBackend):
    name = "lark"


class GenericBackend(PlatformBackend):
    pass


def backend_for(event):
    name = get_event_platform_name(event)
    if name in {"aiocqhttp", "qq_official", "qq_official_webhook"}:
        if name == "aiocqhttp":
            from .onebot import OneBotBackend as Backend
        else:
            from .official import QQOfficialBackend as Backend
        original = getattr(event, "_stealer_original_event", event)
        bot = getattr(original, "bot", None)
        try:
            backend = _clients.get(bot)
            if not isinstance(backend, Backend):
                backend = Backend()
                _clients[bot] = backend
            return backend
        except TypeError:
            return Backend()
    return {"telegram": TelegramBackend, "lark": LarkBackend}.get(name, GenericBackend)()


def message_parts(event, *, quoted=False):
    return backend_for(event).extract_inbound_media(event, quoted=quoted)
