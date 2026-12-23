"""管理员采集 QQ 图片，统一进入人工审核池。"""
import asyncio
from pathlib import Path
from urllib.parse import urlsplit

from ..platforms.onebot import OneBotBackend, owner, store_fields, target
from ..platforms.registry import backend_for


def image_segments(items, *, stickers_only=False, depth=0):
    if depth > 6 or not isinstance(items, list):
        return
    for item in items:
        if not isinstance(item, dict):
            continue
        kind = item.get("type")
        data = item.get("data") or {}
        if kind in ("image", "mface", "marketface") and isinstance(data, dict):
            if stickers_only and kind == "image" and not data.get("emoji_id") and str(
                    data.get("sub_type", data.get("subType"))) != "1":
                continue
            yield data
        elif kind in ("forward", "node") or not kind:
            node = data if kind else item
            if isinstance(node, dict):
                yield from image_segments(node.get("content") or node.get("message") or node.get("messages"),
                                          stickers_only=stickers_only, depth=depth + 1)


async def forward_images(backend, event, resource, limit):
    """按资源 ID 去重，限制嵌套转发的请求数和图片数。"""
    pending = [resource]
    seen = set()
    images = []
    while pending and len(seen) < 10 and len(images) < limit:
        ref = pending.pop()
        if not ref or ref in seen:
            continue
        seen.add(ref)
        result = await backend.action(event, "get_forward_msg", id=ref)
        nodes = result.get("messages", []) if isinstance(result, dict) else result
        for image in image_segments(nodes):
            images.append(image)
            if len(images) >= limit:
                break
        for node in nodes or []:
            if not isinstance(node, dict):
                continue
            for part in node.get("message") or node.get("content") or []:
                if isinstance(part, dict) and part.get("type") == "forward":
                    data = part.get("data", {})
                    if not data.get("content") and data.get("id"):
                        pending.append(str(data["id"]))
    return images


async def fetch(backend, event, mode, count, resource):
    if mode == "qq_fav":
        if (await backend.detect_capabilities(event)).custom_face:
            try:
                return await backend.action(event, "fetch_custom_face_detail", count=count)
            except Exception:
                pass
        return await backend.action(event, "fetch_custom_face", count=count)
    if mode == "forward":
        return await forward_images(backend, event, resource, count)
    group = target(event).get("group_id")
    if not group:
        return "无法识别当前 QQ 群号。"
    if mode == "album":
        if not resource:
            albums = await backend.action(event, "get_group_album_list", group_id=group)
            return "\n".join(f"{a['id']}  {a['name']}" for a in albums[:30]) or "暂无群相册"
        images = []
        cursor = ""
        seen = set()
        while len(images) < count and cursor not in seen:
            seen.add(cursor)
            result = await backend.action(event, "get_group_album_media_list", group_id=group,
                                          album_id=resource, attach_info=cursor)
            for row in result["mediaList"]:
                image = (row.get("image") or {}).get("defaultUrl")
                if image:
                    images.append(image)
                    if len(images) >= count:
                        break
            cursor = result.get("nextAttachInfo")
            if not cursor:
                break
        return images
    if mode == "essence":
        items = await backend.action(event, "get_essence_msg_list", group_id=group)
        messages = []
        for item in items[:count]:
            if not item.get("content") and item.get("message_id"):
                item = await backend.action(event, "get_msg", message_id=item["message_id"])
            messages.append(item)
        return image_segments(messages)
    result = await backend.action(event, "get_group_msg_history", group_id=group, count=count)
    return image_segments(result["messages"][-count:], stickers_only=True)


async def import_qq(plugin, event, mode, count=100, resource=""):
    backend = backend_for(event)
    if not isinstance(backend, OneBotBackend):
        return "请在 OneBot QQ 会话中执行。"
    if mode not in {"qq_fav", "forward"} and not event.get_group_id():
        return "请在目标群中执行。"
    count = min(500, max(1, count))
    db = plugin.db_service
    capacity = plugin.plugin_config.steal_pool_capacity
    try:
        items = await fetch(backend, event, mode, count, resource)
    except Exception:
        return "读取 QQ 数据失败，请检查协议端是否支持该接口及当前账号权限。"
    if isinstance(items, str):
        return items
    if items is None:
        return "协议端未返回数据。"
    added = skipped = 0
    seen = set()
    downloader = plugin.event_handler._image_download_service
    for item in items:
        if added + skipped >= count:
            break
        if await asyncio.to_thread(db.count_pending) >= capacity:
            return f"待审核池已满，本次新增 {added} 张，跳过 {skipped} 张。"
        data = item if isinstance(item, dict) else {"url": item}
        url = data.get("url") or data.get("cdnurl")
        if not url and data.get("file"):
            cached = await backend.download_fallback(event, data["file"])
            url = getattr(cached, "url", None)
        if not isinstance(url, str) or url in seen or not url.startswith(("https://", "http://")):
            skipped += 1
            continue
        try:
            host = urlsplit(url).hostname or ""
        except ValueError:
            skipped += 1
            continue
        if not host.endswith((".qq.com", ".qpic.cn", ".gtimg.cn", ".qlogo.cn", ".qq.com.cn")):
            skipped += 1
            continue
        seen.add(url)
        origin = f"group:{event.get_group_id()}" if event.get_group_id() else f"user:{event.get_sender_id()}"
        meta = {"source": mode, "origin_target": origin}
        if mode == "qq_fav":
            meta.update(retention_class="pinned", custom_face_owner=owner(event),
                        custom_face_id=data.get("emoji_id") or data.get("resId") or data.get("md5"),
                        custom_face_md5=data.get("md5"))
        elif data.get("emoji_id"):
            meta.update(store_fields(data))
        path, _ = await downloader.download_to_temp(url, allow_redirects=False)
        if not path:
            skipped += 1
            continue
        try:
            ok, _ = await plugin._process_image(event, path, is_temp=True, is_platform_emoji=True,
                                                extra_meta=meta, to_pending=True)
            added += int(ok)
            skipped += int(not ok)
        finally:
            await asyncio.to_thread(Path(path).unlink, missing_ok=True)
    suffix = "审核通过后进入「QQ 表情包」。" if mode == "qq_fav" else ""
    return f"新增待审核 {added} 张，重复、无效或下载失败 {skipped} 张。{suffix}"
