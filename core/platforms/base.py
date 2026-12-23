"""平台能力与回执契约。"""
from dataclasses import dataclass


@dataclass(frozen=True)
class PlatformCapabilities:
    name: str
    implementation: str = ""
    custom_face: bool = False


@dataclass(frozen=True)
class DeliveryReceipt:
    mode: str
    message_id: str = ""
    uncertain: bool = False


class PlatformBackend:
    name = "generic"

    async def detect_capabilities(self, event):
        return PlatformCapabilities(self.name)

    def extract_inbound_media(self, event, *, quoted=False):
        parts = list(event.get_messages())
        if quoted:
            for part in tuple(parts):
                if type(part).__name__ == "Reply":
                    parts.extend(getattr(part, "chain", None) or [])
        return parts

    async def send_emoji(self, event, asset, *, reply_to_trigger=False):
        return None

    async def send_reaction(self, event, emoji_hint):
        return False

    async def recall_message(self, event, message_id):
        return False

    async def download_fallback(self, event, media_ref):
        return None
