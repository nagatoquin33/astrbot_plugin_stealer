"""一次性审图凭据和官机图库翻页。"""
import asyncio
from pathlib import Path

from .qq_callback_event import source_sender
from .qq_menu import build_keyboard, PanelButton, send_keyboard
from ..processing.pending_promotion import approve_one
from ..util.blacklist import add_blacklist_hash
from ..util.safe_io import safe_remove_file


async def review(menu, event, skipped=None):
    if not menu.supports_buttons(event) or not event.is_admin():
        await event.send(event.plain_result("请使用 QQ 官机管理员账号或在 WebUI 审核。"))
        return
    skipped = skipped or set()
    db = menu.plugin.db_service
    page = 1
    while True:
        rows, total, _ = await asyncio.to_thread(db.get_pending_paginated, page=page, page_size=50)
        row = next((r for r in rows if r["id"] not in skipped
                    and r["review_status"] not in ("processing", "queued") and Path(r["path"]).is_file()), None)
        if row:
            break
        if page * 50 >= total:
            await event.send(event.plain_result("本轮暂无待审核图片。"))
            return
        page += 1
    previous = menu._owners.get(menu._owner(event))
    if previous:
        menu._discard(previous)
    token = menu._session_for(event)
    session = menu._sessions[token]
    session.pending = (row["id"], row["hash"], skipped)
    menu.interactions.bind(session.event.bot)
    buttons = [[PanelButton("通过", "approve", True), PanelButton("驳回", "reject"),
                PanelButton("拉黑", "block"), PanelButton("跳过", "skip")]]
    keyboard = build_keyboard(buttons, source_sender(event)[0], token)
    title = f"待审 #{row['id']} · 仅管理员本人可操作"
    try:
        if await markdown_picture(menu, event, row["path"], title, keyboard):
            return
        from ..platforms.registry import backend_for
        backend = backend_for(event)
        receipt = await backend.send_emoji(event, {"db": db, "path": row["path"],
            "cache": getattr(menu.plugin.plugin_config, "qqofficial_media_cache_enabled", True)})
        if not receipt:
            await event.send(event.make_result().file_image(row["path"]))
        await send_keyboard(event, title, keyboard)
    except Exception:
        menu._discard(token)
        await event.send(event.plain_result("审图卡片发送失败，请在 WebUI 审核。"))


async def decide(menu, event, token, action, session):
    if not session.pending:
        return
    pid, digest, skipped = session.pending
    session.pending = None
    menu._discard(token)
    db = menu.plugin.db_service
    row = await asyncio.to_thread(db.get_pending, pid)
    if not row or row["hash"] != digest or row["review_status"] in ("queued", "processing"):
        await event.send(event.plain_result("此图片已处理，请重新打开审核面板。"))
        return
    if action == "approve":
        ok, _ = await approve_one(menu.plugin, db, pid)
        if not ok:
            await event.send(event.plain_result("审批失败，请在 WebUI 检查。"))
            return
    elif action in {"reject", "block"}:
        async with db.file_lock:
            removed = await asyncio.to_thread(db.delete_pending, pid)
            if removed:
                await safe_remove_file(removed["path"])
        if removed and action == "block" and not await add_blacklist_hash(menu.plugin, digest):
            await event.send(event.plain_result("已驳回，但加入黑名单失败。"))
    skipped.add(pid)
    await review(menu, event, skipped)


async def list_keyboard(menu, event, category, size, page, pages):
    token = menu._session_for(event)
    session = menu._sessions[token]
    session.pagination = (category, size, page, pages)
    menu.interactions.bind(session.event.bot)
    buttons = []
    if page > 1:
        buttons.append(PanelButton("上一页", "prev"))
    if page < pages:
        buttons.append(PanelButton("下一页", "next"))
    buttons.append(PanelButton("随机试发", "random", True))
    keyboard = build_keyboard([buttons], source_sender(event)[0], token)
    await send_keyboard(event, f"图库 · {page}/{pages}", keyboard)


async def markdown_picture(menu, event, path, title, keyboard):
    if not getattr(menu.plugin.plugin_config, "qqofficial_markdown_media_enabled", False):
        return False
    from ..platforms.markdown_media import upload
    try:
        ref = await upload(event, menu.plugin.db_service, path)
        await send_keyboard(event, f"{title}\n![表情]({ref})", keyboard)
        return True
    except TimeoutError:
        raise
    except Exception:
        return False
