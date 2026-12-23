"""Static command registration and delegation contract checks."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.asyncio
async def test_real_startup_registers_api_and_list_command_works_with_empty_database():
    from astrbot_plugin_stealer.main import Main

    routes = {}

    def register(path, handler, methods, description):
        routes[path] = handler

    plugin = Main(SimpleNamespace(register_web_api=register))
    messages = [
        message async for message in plugin.list_images(
            SimpleNamespace(plain_result=lambda text: text)
        )
    ]
    assert routes["/astrbot_plugin_stealer/analyze"] == plugin.plugin_api.handle_analyze_image
    assert messages and "暂无" in messages[0]
    assert plugin.db_service.count_total() == 0


def _main_tree() -> ast.Module:
    return ast.parse((ROOT / "main.py").read_text(encoding="utf-8"))


def test_meme_command_group_and_expected_subcommands_are_registered():
    tree = _main_tree()
    groups = set()
    commands = set()
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for decorator in node.decorator_list:
            if not isinstance(decorator, ast.Call) or not decorator.args:
                continue
            arg = decorator.args[0]
            if not isinstance(arg, ast.Constant) or not isinstance(arg.value, str):
                continue
            func = decorator.func
            if isinstance(func, ast.Attribute) and func.attr == "command_group":
                groups.add(arg.value)
            elif isinstance(func, ast.Attribute) and func.attr == "command":
                commands.add(arg.value)

    assert "meme" in groups
    assert commands == {
        "on", "off", "auto_on", "auto_off", "group", "偷",
        "natural_analysis", "emotion_stats", "clear_emotion_cache", "status",
        "sync_qq_fav", "harvest", "album", "essence", "review",
        "tag_stats", "clean", "capacity", "list", "delete", "blacklist",
        "scope", "rebuild_index", "menu", "random", "close",
    }


def test_registered_command_methods_route_to_their_handlers():
    source = (ROOT / "main.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    delegated = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.AsyncFunctionDef):
            continue
        segment = ast.get_source_segment(source, node) or ""
        if any(f"self.{name}." in segment for name in ("command_handler", "image_commands", "index_commands", "target_commands")):
            delegated.add(node.name)
    assert {
        "meme_on", "meme_off", "auto_on", "auto_off", "group_filter", "capture",
        "toggle_natural_analysis", "emotion_analysis_stats", "clear_emotion_cache",
        "status", "tag_stats", "clean", "enforce_capacity", "list_images",
        "delete_image", "blacklist_image", "set_image_scope", "rebuild_index",
    } <= delegated


def test_public_and_admin_command_permissions_match_function_panel():
    permissions = {}
    for node in ast.walk(_main_tree()):
        if not isinstance(node, ast.AsyncFunctionDef):
            continue
        command = None
        admin = False
        for decorator in node.decorator_list:
            if not isinstance(decorator, ast.Call) or not decorator.args:
                continue
            func = decorator.func
            if not isinstance(func, ast.Attribute):
                continue
            if isinstance(func.value, ast.Name) and func.value.id == "meme" and func.attr == "command":
                command = decorator.args[0].value
            if func.attr == "permission_type" and isinstance(decorator.args[0], ast.Attribute):
                admin = decorator.args[0].attr == "ADMIN"
        if command:
            permissions[command] = admin
    assert {command for command, admin in permissions.items() if not admin} == {
        "menu", "status", "emotion_stats", "random", "close",
    }
    for command in {
        "on", "off", "auto_on", "auto_off", "偷", "natural_analysis", "group",
        "list", "tag_stats", "clear_emotion_cache", "rebuild_index", "clean", "capacity",
        "sync_qq_fav", "harvest", "album", "essence", "review",
        "delete", "blacklist", "scope",
    }:
        assert permissions[command], command


@pytest.mark.asyncio
async def test_clean_command_does_not_run_as_part_of_tag_stats():
    from core.commands.command_handler import CommandHandler

    cleaned = []

    async def clean_raw():
        cleaned.append(True)
        return 2

    def get_tag_stats(_top_n):
        return {
            "total_emojis": 1,
            "total_with_tags": 1,
            "zero_tag_count": 0,
            "top_tags": [{"tag": "happy", "count": 1}],
            "single_use_tags": [],
            "top_scenes": [],
        }

    plugin = SimpleNamespace(
        db_service=SimpleNamespace(get_tag_stats=get_tag_stats),
        event_handler=SimpleNamespace(_clean_raw_directory=clean_raw),
    )
    handler = CommandHandler(plugin)
    event = SimpleNamespace(plain_result=lambda text: text)

    stats = [message async for message in handler.tag_stats(event)]
    assert len(stats) == 1
    assert "标签统计" in stats[0]
    assert cleaned == []

    invalid = [message async for message in handler.clean(event, "categories")]
    assert "用法: /meme clean" in invalid[0]
    assert cleaned == []

    results = [message async for message in handler.clean(event)]
    assert results == ["✅ raw目录清理完成，共删除 2 张原始图片"]
    assert cleaned == [True]


@pytest.mark.asyncio
async def test_toggle_commands_persist_and_report_save_failure(monkeypatch):
    from astrbot_plugin_stealer.main import Main

    backing = {
        "steal_meme": False,
        "auto_send_meme": False,
        "enable_natural_emotion_analysis": False,
    }
    plugin = Main(SimpleNamespace(register_web_api=lambda *_args: None), backing)
    event = SimpleNamespace(plain_result=lambda text: text)

    for name, key, expected in (
        ("meme_on", "steal_meme", True),
        ("meme_off", "steal_meme", False),
        ("auto_on", "auto_send_meme", True),
        ("auto_off", "auto_send_meme", False),
    ):
        messages = [message async for message in getattr(plugin, name)(event)]
        assert messages and not messages[0].startswith("❌")
        assert backing[key] is expected

    messages = [
        message async for message in plugin.toggle_natural_analysis(event, "ON")
    ]
    assert messages and not messages[0].startswith("❌")
    assert backing["enable_natural_emotion_analysis"] is True

    monkeypatch.setattr(plugin, "update_config", lambda _updates: False)
    failed = [message async for message in plugin.meme_off(event)]
    assert failed and failed[0].startswith("❌")
    assert backing["steal_meme"] is False


@pytest.mark.asyncio
async def test_direct_review_and_image_capture_stop_propagation(monkeypatch):
    from unittest.mock import AsyncMock, Mock
    from astrbot.api.message_components import Image
    from astrbot_plugin_stealer.main import Main
    from astrbot_plugin_stealer.core.commands import qq_review
    event = SimpleNamespace(stop_event=Mock(), get_messages=lambda: [Image()])
    capture = AsyncMock()
    plugin = SimpleNamespace(event_handler=SimpleNamespace(_handle_force_capture=capture), menu_commands=object())
    monkeypatch.setattr(qq_review, "review", AsyncMock())
    await Main.review(plugin, event)
    event.stop_event.assert_called_once()
    event.stop_event.reset_mock()
    assert [item async for item in Main.capture(plugin, event)] == []
    event.stop_event.assert_called_once()
    capture.assert_awaited_once()
