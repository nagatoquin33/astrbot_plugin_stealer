"""平台资产、协议降级和真实 SQLite 生命周期。"""
import asyncio
import sqlite3
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

from core.db.database_service import DatabaseService
from core.events.image_download_service import ImageDownloadService
from core.events.emoji_delivery import EmojiDeliveryUncertain
from core.platforms.official import QQOfficialBackend
from core.platforms.onebot import OneBotBackend
from core.platforms.registry import backend_for, message_parts
from core.commands.qq_import import image_segments
from core.platforms.feedback import remember, receive


@pytest.mark.asyncio
async def test_migrate_reuse_and_feedback(tmp_path):
    path = tmp_path / "library.db"
    db = DatabaseService(path)
    await db.insert_batch([dict(path="old", hash="old", category="happy", tags=["hi"])])
    with db._get_connection() as conn:
        conn.execute("UPDATE meta SET value=9 WHERE key='schema_version'")
        conn.execute("DROP TABLE emoji_platform_asset")
        conn.execute("DROP TABLE platform_media_cache")
        conn.execute("ALTER TABLE emoji_pending DROP COLUMN platform_json")
    db = DatabaseService(path, reuse_connections=True)
    with db._get_connection() as conn:
        assert conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()[0] == "10"
    with db._get_connection() as other:
        assert other is conn
    view = db.get_readonly_index_view()
    with pytest.raises(TypeError):
        view["old"]["tags"].append("bad")
    assert db.get_readonly_index_view() is view
    snapshot = db.get_index_cache_readonly()
    snapshot["old"]["tags"].append("new")
    assert view["old"]["tags"] == ["hi"]
    version = db.get_corpus_signature()
    await asyncio.gather(*(asyncio.to_thread(db.increment_usage_sync, "old") for _ in range(8)))
    assert db.get_readonly_index_view()["old"]["use_count"] == 8
    db.add_feedback("old", 1)
    assert db.feedback_scores(["old"]) == {"old": 1}
    assert version == db.get_corpus_signature()
    db.close()
    with pytest.raises(sqlite3.ProgrammingError):
        conn.execute("SELECT 1")


@pytest.mark.asyncio
async def test_stream_download_aborts_before_last_chunk():
    service = ImageDownloadService()
    service.MAX_BYTES = 5
    class Response:
        status = 200
        headers = {}

        async def __aenter__(self):
            self.content = self
            return self

        async def __aexit__(self, *args):
            pass

        async def iter_chunked(self, size):
            yield b"123"
            yield b"456"
            pytest.fail("超限后仍继续读取")
    service.get_session = AsyncMock(return_value=NS(get=lambda *a, **kw: Response()))
    assert await service.download_to_temp("https://example.test") == (None, False)


def event_for(platform="aiocqhttp"):
    return NS(get_platform_name=lambda: platform, get_self_id=lambda: "33", get_group_id=lambda: "12",
              unified_msg_origin="qq:group:12", bot=NS(call_action=AsyncMock()),
              message_obj=NS(message_id="23", raw_message=NS(group_openid="group")))


@pytest.mark.asyncio
async def test_official_ttl_retry_and_quota(tmp_path):
    event = event_for("qq_official_webhook")
    service = backend_for(event)
    assert isinstance(service, QQOfficialBackend)
    event.IMAGE_FILE_TYPE = 1
    event.upload_group_and_c2c_image = AsyncMock(side_effect=[dict(file_info=k, ttl=3600) for k in ("a", "b")])
    post = AsyncMock(side_effect=[{"id": i} for i in range(4)] + [RuntimeError("file_info invalid"), {"id": 5}])
    event.bot.api = NS(post_group_message=post)
    event._extract_self_ref_idx = lambda raw: "REFIDX_9"
    path = tmp_path / "image.png"
    path.write_bytes(b"example")
    db = DatabaseService(tmp_path / "test.db")
    asset = dict(db=db, path=path, cache=True)
    for _ in range(5):
        await service.send_emoji(event, asset, reply_to_trigger=True)
    with pytest.raises(RuntimeError):
        await service.send_emoji(event, asset)
    assert event.upload_group_and_c2c_image.await_count == 2
    assert [c.kwargs["msg_seq"] for c in post.await_args_list] == [1, 2, 3, 4, 5, 6]
    assert post.await_args.kwargs["message_reference"]["message_id"] == "REFIDX_9"
    db.cache_media("key", "sha", "stale", 30)
    assert db.cached_media("key", "sha") is None


@pytest.mark.asyncio
async def test_onebot_replay_route_fallback_and_timeout(tmp_path):
    event = event_for()
    backend = OneBotBackend()
    cfg = NS(send_meme_as_gif=False, onebot_transport_mode="file_uri")
    asset = dict(path=str(tmp_path / "a.gif"), config=cfg, summary="hi", qq_emoji_id="1",
                 qq_emoji_package_id="2", qq_key="key", encode=AsyncMock(return_value=[{"type": "image"}]))
    call = event.bot.call_action
    call.return_value = {"app_name": "NapCat"}
    await backend.detect_capabilities(event)
    call.reset_mock()
    call.side_effect = [RuntimeError("invalid sticker"), RuntimeError("path missing"), {"message_id": 123}]
    result = await backend.send_emoji(event, asset, reply_to_trigger=True)
    assert result.message_id == "123"
    first, second, last = call.await_args_list
    assert first.kwargs["message"][1]["type"] == "mface"
    assert second.kwargs["message"][1]["data"]["file"].startswith("file://")
    assert last.kwargs["self_id"] == 33 and last.kwargs["message"][0]["type"] == "reply"
    call.side_effect = TimeoutError("timeout")
    with pytest.raises(EmojiDeliveryUncertain):
        await backend.send_emoji(event, asset)
    assert call.await_count == 4


@pytest.mark.asyncio
async def test_custom_face_and_feedback(tmp_path):
    event = event_for()
    service = OneBotBackend()
    event.bot.call_action.side_effect = [{"app_name": "SnowLuma"}, {"message_id": 51}, {}]
    result = await service.send_emoji(event, dict(config=NS(send_meme_as_gif=False), path="x",
                                      custom_face_owner="33", custom_face_id="face"))
    assert result.mode == "custom_face"
    plugin = NS(db_service=DatabaseService(tmp_path / "db"))
    await plugin.db_service.insert_batch([dict(path="x", category="happy", hash="h")])
    remember(plugin, event, result.message_id, "x")
    raw = dict(notice_type="group_msg_emoji_like", likes=[dict(emoji_id="128077")], message_id=51)
    event.message_obj.raw_message = raw
    await receive(plugin, event)
    assert plugin.db_service.feedback_scores(["x"]) == {"x": 1}
    raw["likes"] = [dict(emoji_id="128078")]
    event.is_admin = lambda: False
    await receive(plugin, event)
    assert event.bot.call_action.await_count == 2
    event.is_admin = lambda: True
    await receive(plugin, event)
    assert event.bot.call_action.await_args.args == ("delete_msg",)


def test_quoted_components_and_history():
    reply = type("Reply", (), {"chain": ["image"]})()
    event = event_for()
    event.get_messages = lambda: [reply]
    assert message_parts(event) == [reply]
    assert message_parts(event, quoted=True)[-1] == "image"
    nested = [{"type": "node", "data": {"content": [
        {"type": "image", "data": {"file": "photo"}},
        {"type": "mface", "data": {"url": "sticker"}}]}}]
    assert list(image_segments(nested, stickers_only=True)) == [{"url": "sticker"}]
    assert len(list(image_segments(nested))) == 2


@pytest.mark.asyncio
async def test_two_sessions_can_select_concurrently():
    from core.search.meme_selector import MemeSelector
    selector = MemeSelector.__new__(MemeSelector)
    selector.plugin = NS(plugin_config=NS(smart_meme_selection=True, persona_character_isolation=False))
    selector.normalize_category = lambda value: value
    selector._selection_strategy = NS(_get_candidate_categories=lambda value: [value])
    started = set()
    both = asyncio.Event()

    async def select(*args, event, **kwargs):
        started.add(event.unified_msg_origin)
        if len(started) == 2:
            both.set()
        await asyncio.wait_for(both.wait(), 1)
        return "selected"

    selector._smart_select_service = NS(_select_emoji_smart_impl=select)
    assert await asyncio.gather(*(selector.select_emoji("happy", "hi", NS(unified_msg_origin=group))
                                  for group in ("g1", "g2"))) == ["selected", "selected"]


@pytest.mark.asyncio
async def test_unsupported_actions_and_history_are_account_scoped():
    from core.commands.qq_import import fetch
    backend = OneBotBackend()
    event = event_for()
    event.bot.call_action.side_effect = [
        {"app_name": "other"}, RuntimeError("not supported"),
        {"messages": [{"message": [{"type": "image", "data": {"sub_type": 1}}]}]},
    ]
    assert (await backend.detect_capabilities(event)).implementation == "unknown"
    assert await backend.download_fallback(event, "a") is None
    assert await backend.download_fallback(event, "b") is None
    items = await fetch(backend, event, "history", 100, "")
    assert list(items) == [{"sub_type": 1}]
    event.bot.call_action.assert_awaited_with("get_group_msg_history", group_id=12, count=100, self_id=33)


@pytest.mark.parametrize("group,user", [("g", None), (None, "u")])
def test_callback_uses_fresh_credentials(group, user):
    from core.commands.qq_callback_event import callback_event
    backend = QQOfficialBackend()
    event = event_for("qq_official")
    event.bot.api = NS(_http=NS())
    for i in range(7):
        callback = callback_event(event, NS(event_id=f"click-{i}"), True)
        assert backend.sequence(callback, "original", group, user) == 1
        assert backend.sequence(callback, "original", group, user) == 2
    assert backend.sequence(event, "original", group, user) == 1
    event.message_obj.timestamp = 1
    callback = callback_event(event, NS(event_id="fresh"), True)
    assert backend.sequence(callback, "original", group, user) == 1


@pytest.mark.asyncio
async def test_official_rejections_and_unknown_delivery(tmp_path):
    event = event_for("qq_official")
    path = tmp_path / "img.png"
    path.write_bytes(b"img")
    event.IMAGE_FILE_TYPE = 1
    event.upload_group_and_c2c_image = AsyncMock(return_value={"file_info": "abc"})
    post = AsyncMock(side_effect=[PermissionError("denied"), TimeoutError(), ConnectionError(), None, {}])
    event.bot.api = NS(post_group_message=post)
    service = QQOfficialBackend()
    asset = dict(path=path, db=None, cache=False)
    with pytest.raises(PermissionError):
        await service.send_emoji(event, asset)
    for _ in range(4):
        with pytest.raises(EmojiDeliveryUncertain):
            await service.send_emoji(event, asset)


@pytest.mark.asyncio
async def test_feedback_victory_is_safe_and_commands_stop():
    from unittest.mock import Mock
    event = event_for()
    plugin = NS(db_service=NS(add_feedback=Mock()))
    event.is_admin = lambda: True
    event.stop_event = Mock()
    remember(plugin, event, 1, "face")
    raw = dict(notice_type="group_msg_emoji_like", message_id=1, likes=[dict(emoji_id="79")])
    event.message_obj.raw_message = raw
    await receive(plugin, event)
    event.bot.call_action.assert_not_awaited()
    raw["likes"] = [dict(emoji_id="77")]
    await receive(plugin, event)
    event.bot.call_action.assert_awaited_once_with("delete_msg", message_id=1, self_id=33)
    event.stop_event.assert_not_called()
    event.message_obj.raw_message = {}
    event.message_str = "撤回"
    event.get_messages = lambda: [type("Reply", (), {"id": 2})()]
    await receive(plugin, event)
    event.stop_event.assert_not_called()
    remember(plugin, event, 2, "face")
    await receive(plugin, event)
    event.stop_event.assert_called_once()


@pytest.mark.asyncio
async def test_account_and_album_paging():
    from core.commands.qq_import import fetch
    backend = OneBotBackend()
    event = event_for()
    event.get_self_id = lambda: "bot-abc"
    event.bot.call_action.side_effect = [
        dict(mediaList=[{"image": {"defaultUrl": {"url": "first"}}}], nextAttachInfo="x"),
        dict(mediaList=[{"image": {"defaultUrl": {"url": "second"}}}], nextAttachInfo="x")]
    rows = await fetch(backend, event, "album", 5, "album42")
    assert [r["url"] for r in rows] == ["first", "second"]
    assert "self_id" not in event.bot.call_action.await_args.kwargs
    assert event.bot.call_action.await_args.kwargs["attach_info"] == "x"


@pytest.mark.asyncio
async def test_partial_asset_update_and_batched_feedback(tmp_path):
    db = DatabaseService(tmp_path / "db")
    await db.insert_batch([dict(path="x", hash="h", category="happy", custom_face_id="saved")])
    db.add_feedback("x", 1)
    with db._get_connection() as conn:
        db._save_asset(conn, "x", {"qq_key": "key"})
    assert db.get_platform_asset("x")["custom_face_id"] == "saved"
    assert db.feedback_scores([]) == {}
    assert db.feedback_scores([str(i) for i in range(1200)] + ["x"]) == {"x": 1}


def test_idle_limit_does_not_leave_closed_thread_local_connection(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    db = DatabaseService(tmp_path / "idle.db", reuse_connections=True)
    db._MAX_IDLE_CONNECTIONS = 1
    with ThreadPoolExecutor(max_workers=1) as pool:
        for _ in range(2):
            assert pool.submit(db.count_total).result() == 0
            assert len(db._connections) == 1
    db.close()


@pytest.mark.asyncio
async def test_onebot_empty_account_and_non_numeric_session(tmp_path):
    from core.platforms.onebot import send_cards
    event = event_for()
    event.get_self_id = lambda: ""
    backend = OneBotBackend()
    event.bot.call_action.return_value = {"message_id": 33}
    asset = dict(path="x", config=NS(send_meme_as_gif=False), encode=AsyncMock(return_value=[]))
    await backend.send_emoji(event, asset)
    assert "self_id" not in event.bot.call_action.await_args.kwargs
    event.get_group_id = lambda: "group:one"
    assert await backend.send_emoji(event, asset) is None
    assert event.bot.call_action.await_count == 1
    event.get_group_id = lambda: "12"
    event.get_self_id = lambda: "33"
    path = tmp_path / "sticker.gif"
    path.write_bytes(b"gif")
    await send_cards(event, [dict(file_exists=True, path=str(path), index=1, category="happy")])
    assert event.bot.call_action.await_args.kwargs["messages"][0]["data"]["content"][1]["data"]["file"] == "base64://Z2lm"


@pytest.mark.asyncio
async def test_official_callback_keyboard_and_image_share_one_window(tmp_path):
    from core.commands.qq_callback_event import callback_event
    from core.commands.qq_menu import send_keyboard
    class Bot:
        pass
    event = event_for("qq_official")
    event.bot = Bot()
    post = AsyncMock(return_value={"id": "ok"})
    event.bot.api = NS(post_group_message=post, _http=NS())
    event.message_obj.raw_message.id = "23"
    event.IMAGE_FILE_TYPE = 1
    event.upload_group_and_c2c_image = AsyncMock(return_value={"file_info": "abc"})
    path = tmp_path / "img.png"
    path.write_bytes(b"img")
    for i in range(6):
        callback = callback_event(event, NS(event_id=f"click{i}"), True)
        service = backend_for(callback)
        assert service is backend_for(event)
        await service.send_emoji(callback, dict(path=path, db=None, cache=False))
        await send_keyboard(callback, "review", {})
        calls = post.await_args_list[-2:]
        assert [call.kwargs["msg_seq"] for call in calls] == [1, 2]
        assert all(call.kwargs["event_id"] == f"click{i}" and "msg_id" not in call.kwargs for call in calls)


@pytest.mark.asyncio
async def test_qq_status_is_separate(tmp_path):
    from core.commands.command_handler import CommandHandler
    db = DatabaseService(tmp_path / "db")
    await db.insert_batch([dict(path="x", hash="h", category="happy", source="qq_fav")])
    handler = CommandHandler(NS(db_service=db, plugin_config=NS(steal_meme=True, auto_send_meme=True, max_reg_num=10)))
    output = [item async for item in handler.status(NS(plain_result=str))]
    assert "QQ：1" in output[0] and "表情：1" in output[0] and "自动淘汰计数：0/10" in output[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("ttl", [None, "unknown"])
async def test_markdown_media_reuses_upload_without_valid_ttl(tmp_path, monkeypatch, ttl):
    import sys
    from unittest.mock import MagicMock
    from core.platforms import markdown_media
    event = event_for("qq_official")
    url = "qqbot-media://image/v1/token"
    request = AsyncMock(side_effect=[{"presigned_url": "https://example.test", "upload_id": "up"},
                                     {"url": url, "ttl": ttl}])
    event.bot.api = NS(_http=NS(request=request))
    monkeypatch.setitem(sys.modules, "botpy.http", NS(Route=lambda method, path: path))
    client = MagicMock()
    client.__aenter__.return_value = client
    client.put.return_value.__aenter__.return_value = NS(headers={}, raise_for_status=lambda: None)
    monkeypatch.setattr(markdown_media.aiohttp, "ClientSession", lambda **kwargs: client)
    path = tmp_path / "test.png"
    path.write_bytes(b"image")
    db = DatabaseService(tmp_path / "media.db")
    for _ in range(2):
        assert await markdown_media.upload(event, db, path) == url
    client.put.assert_called_once()
    assert request.await_count == 2
