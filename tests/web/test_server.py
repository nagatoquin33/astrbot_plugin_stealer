#!/usr/bin/env python3
"""WebUI 预览测试服务器 - 在无 AstrBot 环境下预览 pages/dashboard。

用法:
    python tests/web/test_server.py [--port 8091]

- 静态托管 pages/dashboard/{index.html,app.js,app.css,bili.css,template.js}
- 注入 mock 版 window.AstrBotPluginPage 桥接（apiGet/apiPost/upload/getLocale/getI18n）
- 按 plugin_api.py 的路由在 /astrbot_plugin_stealer/* 提供 mock API
- 内存数据：库内表情 + 待审核池，支持增删改/审核/批量操作的真实交互预览
"""

import argparse
import asyncio
import base64
import colorsys
import io
import json
import random
import re
import time
import uuid
from pathlib import Path

from aiohttp import web

REPO_ROOT = Path(__file__).resolve().parents[2]
DASHBOARD_DIR = REPO_ROOT / "views" / "dashboard"
I18N_DIR = REPO_ROOT / ".astrbot-plugin" / "i18n"

PLUGIN_BASE = "/astrbot_plugin_stealer"
DEFAULT_PORT = 8091
PENDING_CAPACITY = 200

EMOTIONS = [
    {"key": "happy", "name": "开心", "desc": "快乐、愉悦、满足、好心情"},
    {"key": "sad", "name": "难过", "desc": "悲伤、沮丧、失落、emo"},
    {"key": "angry", "name": "生气", "desc": "愤怒、恼火、不满、暴躁"},
    {"key": "shy", "name": "害羞", "desc": "羞涩、不好意思、腼腆"},
    {"key": "surprised", "name": "惊讶", "desc": "意外、震惊、惊奇、啊？"},
    {"key": "troll", "name": "整活", "desc": "调皮、搞怪、发癫、抽象"},
    {"key": "cry", "name": "哭哭", "desc": "哭泣、流泪、委屈、破防"},
    {"key": "confused", "name": "困惑", "desc": "迷茫、不解、疑惑、问号脸"},
    {"key": "embarrassed", "name": "尴尬", "desc": "社死、窘迫、为难、脚趾抠地"},
    {"key": "love", "name": "喜欢", "desc": "喜爱、爱慕、宠溺、心动"},
    {"key": "disgust", "name": "嫌弃", "desc": "厌恶、反感、讨厌、yue"},
    {"key": "fear", "name": "害怕", "desc": "恐惧、担心、紧张、怂"},
    {"key": "excitement", "name": "兴奋", "desc": "激动、亢奋、嗨、上头"},
    {"key": "tired", "name": "困倦", "desc": "疲惫、困、无力、想躺"},
    {"key": "sigh", "name": "无奈", "desc": "叹气、摆烂、算了、心累"},
    {"key": "thank", "name": "感谢", "desc": "道谢、感恩、收到、爱了"},
    {"key": "dumb", "name": "无语", "desc": "呆住、傻眼、离谱、沉默"},
]

BRIDGE_JS = """(function () {
'use strict';
var BASE = '%BASE%';

function buildQuery(params) {
    if (!params) return '';
    var sp = new URLSearchParams();
    Object.keys(params).forEach(function (k) {
        if (params[k] !== undefined && params[k] !== null) sp.append(k, params[k]);
    });
    var s = sp.toString();
    return s ? '?' + s : '';
}

async function apiGet(endpoint, params) {
    var res = await fetch(BASE + '/' + endpoint + buildQuery(params), { credentials: 'same-origin' });
    return res.json();
}

function base64ToFile(b64, name) {
    var parts = String(b64).split(',');
    var meta = parts[0].match(/:(.*?);/);
    var mime = meta ? meta[1] : 'application/octet-stream';
    var bin = atob(parts[parts.length - 1]);
    var u8 = new Uint8Array(bin.length);
    for (var i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
    try { return new File([u8], name, { type: mime }); } catch (e) {
        return new Blob([u8], { type: mime });
    }
}

async function postMultipart(endpoint, fields, files) {
    var fd = new FormData();
    Object.keys(fields || {}).forEach(function (k) {
        if (k === '_files') return;
        var v = fields[k];
        fd.append(k, (v !== null && typeof v === 'object') ? JSON.stringify(v) : v);
    });
    (files || []).forEach(function (f) {
        fd.append(f.key || 'file', base64ToFile(f.base64, f.name || 'file.png'), f.name || 'file.png');
    });
    var res = await fetch(BASE + '/' + endpoint, { method: 'POST', credentials: 'same-origin', body: fd });
    return res.json();
}

async function apiPost(endpoint, payload) {
    if (payload && Array.isArray(payload._files)) {
        return postMultipart(endpoint, payload, payload._files);
    }
    var res = await fetch(BASE + '/' + endpoint, {
        method: 'POST',
        credentials: 'same-origin',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload || {})
    });
    return res.json();
}

async function upload(endpoint, file) {
    var fd = new FormData();
    fd.append('file', file, file.name);
    var res = await fetch(BASE + '/' + endpoint, { method: 'POST', credentials: 'same-origin', body: fd });
    return res.json();
}

window.AstrBotPluginView = {
    apiGet: apiGet,
    apiPost: apiPost,
    upload: upload,
    getLocale: function () {
        try { return localStorage.getItem('mock_locale') || navigator.language || 'zh-CN'; }
        catch (e) { return 'zh-CN'; }
    },
    setLocale: function (locale) {
        try { localStorage.setItem('mock_locale', locale); } catch (e) {}
        location.reload();
    },
    getI18n: function () { return window.__STEALER_I18N__ || {}; },
    getContext: function () {
        return { locale: this.getLocale(), i18n: this.getI18n() };
    }
};
})();
""".replace("%BASE%", PLUGIN_BASE)


class PreviewState:
    """内存数据源，模拟 db_service + 文件系统。"""

    def __init__(self, seed: bool = True) -> None:
        self.library: list[dict] = []
        self.pending: list[dict] = []
        self.emotions: list[dict] = [dict(item) for item in EMOTIONS]
        self.blacklist: set[str] = set()
        self.batch_tasks: dict[str, dict] = {}
        self.prefs: dict[str, str] = {"theme": "auto", "view": "grid", "sidebar": "expanded"}
        self.characters = [{"key": "atri", "name": "ATRI", "desc": "", "count": 0}]
        self.personas = ["atri", "revenant_fun"]
        self.persona_mapping = {}
        self.persona_isolation = False
        self._next_pending_id = 1
        self._now = int(time.time())
        if seed:
            self._seed()

    # ── 种子数据 ──────────────────────────────────────────────

    def _seed(self) -> None:
        rng = random.Random(42)
        now = self._now
        for idx, emotion in enumerate(EMOTIONS):
            for j in range(rng.randint(1, 3)):
                created = now - (idx * 7 + j * 13) * 3600
                uses = rng.randint(0, 30)
                has_semantics = (j == 0 and idx < 12)
                item = self._new_library_item(
                    category=emotion["key"],
                    emotions=[emotion["key"], EMOTIONS[(idx + 1) % len(EMOTIONS)]["key"]] if has_semantics else [emotion["key"]],
                    desc=f"{emotion['name']}示例表情包 #{idx}{j}" if has_semantics else "",
                    tags=[emotion["name"], "示例"] if has_semantics else [],
                    scenes=rng.choice([["聊天"], ["群聊", "斗图"]]) if has_semantics else [],
                    created_at=created,
                    use_count=uses,
                    last_used_at=created + uses * 600,
                    is_favorite=1 if rng.random() < 0.15 else 0,
                )
                self.library.append(item)

        for k in range(6):
            emotion = EMOTIONS[k % len(EMOTIONS)]
            self.pending.append(
                {
                    "id": self._next_pending_id,
                    "hash": f"pend{self._next_pending_id:04d}" + uuid.uuid4().hex[:8],
                    "category": emotion["key"],
                    "emotions": [emotion["key"], EMOTIONS[(k + 1) % len(EMOTIONS)]["key"]],
                    "tags": [emotion["name"], "待审核"],
                    "desc": f"待审核示例 #{k}",
                    "scenes": ["聊天"],
                    "scope_mode": "public",
                    "origin_target": f"group:1000{k}",
                    "source": "steal",
                    "review_status": "pending",
                    "created_at": now - (k + 1) * 1800,
                    "width": 240,
                    "height": 240,
                    "format": "PNG",
                    "bytes": 4096 + k * 128,
                    "add_method": "auto_steal",
                    "source_url": "",
                    "original_name": f"pending_{k}.png",
                }
            )
            self._next_pending_id += 1

    def _new_library_item(self, **kwargs) -> dict:
        ts = kwargs.get("created_at") or self._now
        data = {
            "hash": kwargs.get("hash") or uuid.uuid4().hex[:12],
            "category": kwargs.get("category") or "happy",
            "tags": list(kwargs.get("tags") or []),
            "desc": str(kwargs.get("desc") or ""),
            "scenes": list(kwargs.get("scenes") or []),
            "emotions": list(kwargs.get("emotions") or []),
            "overlay_text": str(kwargs.get("overlay_text") or ""),
            "scope_mode": str(kwargs.get("scope_mode") or "public"),
            "origin_target": str(kwargs.get("origin_target") or ""),
            "created_at": ts,
            "is_favorite": int(kwargs.get("is_favorite") or 0),
            "character": str(kwargs.get("character") or ""),
            "use_count": int(kwargs.get("use_count") or 0),
            "last_used_at": int(kwargs.get("last_used_at") or 0),
            "width": 240,
            "height": 240,
            "format": "PNG",
            "bytes": 4096,
            "add_method": str(kwargs.get("add_method") or "upload"),
            "reviewed_at": ts,
            "source_url": "",
            "original_name": "",
        }
        return data

    # ── 查询辅助 ──────────────────────────────────────────────

    @staticmethod
    def _match(item: dict, *, q: str, category: str, favorite_only: bool) -> bool:
        if category and item.get("category") != category:
            return False
        if favorite_only and not item.get("is_favorite"):
            return False
        if q:
            haystack = " ".join(
                [
                    " ".join(str(t) for t in item.get("tags") or []),
                    str(item.get("desc") or ""),
                    " ".join(str(s) for s in item.get("scenes") or []),
                ]
            ).lower()
            if not all(term in haystack for term in q.split(maxsplit=7)):
                return False
        return True

    def _category_counts(self, items: list[dict]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for item in items:
            cat = str(item.get("category") or "unknown")
            counts[cat] = counts.get(cat, 0) + 1
        return counts

    def _categories_list(self, items: list[dict]) -> list[dict]:
        name_map = {e["key"]: e["name"] for e in EMOTIONS}
        result = [
            {"key": key, "name": name_map.get(key, key), "count": count}
            for key, count in self._category_counts(items).items()
        ]
        result.sort(key=lambda c: c["count"], reverse=True)
        return result


def generate_placeholder_png(seed_text: str, label: str, size: int = 300) -> bytes:
    """生成确定性彩色占位图。"""
    from PIL import Image, ImageDraw, ImageFont

    rng = random.Random(seed_text)
    h1 = rng.random()
    top = tuple(int(c * 255) for c in colorsys.hsv_to_rgb(h1, 0.45, 0.92))
    bottom = tuple(int(c * 255) for c in colorsys.hsv_to_rgb((h1 + 0.13) % 1.0, 0.55, 0.65))

    img = Image.new("RGB", (size, size), top)
    draw = ImageDraw.Draw(img)
    for y in range(size):
        ratio = y / max(1, size - 1)
        row = tuple(int(top[i] + (bottom[i] - top[i]) * ratio) for i in range(3))
        draw.line([(0, y), (size, y)], fill=row)

    accent_h = (h1 + 0.5) % 1.0
    accent = tuple(int(c * 255) for c in colorsys.hsv_to_rgb(accent_h, 0.7, 0.95))
    cx, cy = size // 2, int(size * 0.42)
    r = int(size * 0.26)
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=accent, outline=(255, 255, 255), width=max(2, size // 60))
    eye_r = max(2, size // 40)
    off = r // 3
    for ex in (cx - off, cx + off):
        draw.ellipse([ex - eye_r, cy - eye_r, ex + eye_r, cy + eye_r], fill=(30, 32, 44))
    draw.arc([cx - r // 2, cy, cx + r // 2, cy + r], start=20, end=160, fill=(30, 32, 44), width=max(2, size // 50))

    font = None
    for candidate in (
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/msyhbd.ttc",
        "C:/Windows/Fonts/simhei.ttf",
    ):
        try:
            font = ImageFont.truetype(candidate, size=max(12, size // 7))
            break
        except OSError:
            continue
    text = label[:12]
    if font is not None:
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text(((size - tw) / 2 - bbox[0], size * 0.78 - th / 2 - bbox[1]), text, font=font, fill=(255, 255, 255))

    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def to_data_url(png_bytes: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")


class PreviewServer:
    """aiohttp 应用工厂 + mock API 实现。"""

    def __init__(self, state: PreviewState | None = None, host: str = "127.0.0.1", port: int = DEFAULT_PORT):
        self.state = state or PreviewState()
        self.host = host
        self.port = port
        self._png_cache: dict[tuple[str, int], bytes] = {}
        self.reanalysis_job = None
        self.reanalysis_hashes = []
        self.reanalysis_results = {}
        self.app = web.Application()
        self._setup_routes()

    # ── 路由 ──────────────────────────────────────────────────

    def _setup_routes(self) -> None:
        r = self.app.router
        r.add_get("/", self.handle_index)
        r.add_get("/index.html", self.handle_index)
        r.add_get("/mock/bridge.js", self.handle_bridge_js)
        r.add_get("/logo.png", self.handle_logo)
        r.add_get("/vaultboy.png", self.handle_vaultboy)
        for filename in (
            "app.js",
            "app.css",
            "light.css",
            "dark.css",
            "minecraft.css",
            "fallout.css",
            "bili.css",
            "host_wallpaper.css",
            "template.js",
            "image_preview_client.js",
            "source_actions.js",
            "source_labels.js",
            "batch_reanalysis.js",
        ):
            r.add_get("/" + filename, self._make_static_handler(filename))
        r.add_get("/vendor/{filename}", self._make_vendor_handler)
        r.add_route("*", PLUGIN_BASE + "/{endpoint:.+}", self.handle_api)
        r.add_get("/{tail:.+}", self.handle_fallback_404)

    async def handle_logo(self, request: web.Request) -> web.Response:
        path = DASHBOARD_DIR / "logo.png"
        if not path.is_file():
            return web.Response(status=404, text="missing logo.png")
        return web.Response(body=path.read_bytes(), content_type="image/png")

    async def handle_vaultboy(self, request: web.Request) -> web.Response:
        path = DASHBOARD_DIR / "vaultboy.png"
        if not path.is_file():
            return web.Response(status=404, text="missing vaultboy.png")
        return web.Response(body=path.read_bytes(), content_type="image/png")

    async def handle_index(self, request: web.Request) -> web.Response:
        html = (DASHBOARD_DIR / "index.html").read_text(encoding="utf-8")
        i18n: dict[str, dict] = {}
        for locale_file in I18N_DIR.glob("*.json"):
            try:
                i18n[locale_file.stem] = json.loads(locale_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
        inject = (
            "<script>window.__STEALER_I18N__ = "
            + json.dumps(i18n, ensure_ascii=False)
            + ";</script>\n"
            + '<script src="/mock/bridge.js"></script>\n'
        )
        html = html.replace("</head>", inject + "</head>", 1)
        return web.Response(text=html, content_type="text/html", charset="utf-8")

    async def handle_bridge_js(self, request: web.Request) -> web.Response:
        return web.Response(text=BRIDGE_JS, content_type="application/javascript", charset="utf-8")

    def _make_static_handler(self, filename: str):
        async def handler(request: web.Request) -> web.Response:
            path = DASHBOARD_DIR / filename
            if not path.is_file():
                return web.Response(status=404, text=f"missing {filename}")
            ctype = "text/css" if filename.endswith(".css") else "application/javascript"
            return web.Response(text=path.read_text(encoding="utf-8"), content_type=ctype, charset="utf-8")

        return handler

    async def _make_vendor_handler(self, request: web.Request) -> web.Response:
        filename = request.match_info["filename"]
        if Path(filename).name != filename or filename != "vue.global.prod.js":
            return web.Response(status=404, text="missing vendor asset")
        path = DASHBOARD_DIR / "vendor" / filename
        if not path.is_file():
            return web.Response(status=404, text=f"missing {filename}")
        return web.Response(
            text=path.read_text(encoding="utf-8"),
            content_type="application/javascript",
            charset="utf-8",
        )

    async def handle_fallback_404(self, request: web.Request) -> web.Response:
        return web.json_response({"success": False, "error": f"not found: {request.match_info['tail']}"}, status=404)

    # ── API 分发 ──────────────────────────────────────────────

    async def handle_api(self, request: web.Request) -> web.Response:
        endpoint = request.match_info["endpoint"].rstrip("/")
        payload: dict = {}
        if request.method == "POST":
            if request.content_type.startswith("multipart/"):
                form = await request.post()
                files = [(k, v) for k, v in form.items() if hasattr(v, "file")]
                payload = {k: v for k, v in form.items() if not hasattr(v, "file")}
                payload["_multipart_files"] = files
            else:
                try:
                    payload = await request.json()
                except (ValueError, TypeError):
                    payload = {}
        handler = getattr(self, "api_" + endpoint.replace("-", "_").replace("/", "_"), None)
        if handler is None:
            return web.json_response({"success": False, "error": f"no mock for {endpoint}"}, status=404)
        try:
            if asyncio.iscoroutinefunction(handler):
                result = await handler(request, payload)
            else:
                result = handler(request, payload)
        except Exception as exc:  # noqa: BLE001 - mock 层统一兜底
            return web.json_response({"success": False, "error": str(exc)}, status=500)
        return web.json_response(result)

    # ── 图片渲染 ──────────────────────────────────────────────

    def _label_for(self, item: dict) -> str:
        name_map = {e["key"]: e["name"] for e in EMOTIONS}
        return name_map.get(item.get("category"), str(item.get("category", "?")))

    def _png_for(self, item: dict, size: int) -> bytes:
        key = (str(item["hash"]), int(size))
        cached = self._png_cache.get(key)
        if cached is None:
            cached = generate_placeholder_png(str(item["hash"]), self._label_for(item), size)
            self._png_cache[key] = cached
        return cached

    # ── GET handlers ──────────────────────────────────────────

    def api_health(self, request, payload):
        return {"success": True, "status": "ok", "service": "emoji-manager-webui-mock",
                "setup": {"capture_enabled": True, "auto_send_enabled": True,
                          "context_enabled": True, "embedding_enabled": False}}

    def api_prefs(self, request, payload):
        valid_themes = {"auto", "dark", "light", "minecraft", "fallout", "bili"}
        aliases = {"midnight": "dark", "sakura": "light"}
        if request.method == "POST":
            theme = aliases.get(str(payload.get("theme") or ""), str(payload.get("theme") or "").strip())
            if theme in valid_themes:
                self.state.prefs["theme"] = theme
            if "view" in payload:
                self.state.prefs["view"] = "list" if payload.get("view") == "list" else "grid"
            if "sidebar" in payload:
                self.state.prefs["sidebar"] = "collapsed" if payload.get("sidebar") == "collapsed" else "expanded"
        return {"success": True, **self.state.prefs}

    def api_stats(self, request, payload):
        st = self.state
        today_start = int(time.time()) - int(time.time()) % 86400
        return {
            "success": True,
            "stats": {
                "total": len(st.library),
                "categories": len(st._category_counts(st.library)),
                "today": sum(1 for m in st.library if m.get("created_at", 0) >= today_start),
            },
        }

    def api_images(self, request, payload):
        st = self.state
        page = max(1, int(request.query.get("page", 1)))
        page_size = max(1, min(int(request.query.get("size", 24)), 200))
        q = str(request.query.get("q", "")).lower().strip()
        category = str(request.query.get("category", "") or "")
        sort_order = str(request.query.get("sort", "newest"))
        favorite_only = str(request.query.get("favorite_only", "false")).lower() == "true"
        if category == "__favorite__":
            category = ""
            favorite_only = True

        library = str(request.query.get("library", ""))
        character = str(request.query.get("character", ""))
        def group(item):
            if item.get("source") == "qq_fav":
                return "qq"
            return "favorites" if item.get("is_favorite") else "characters" if item.get("character") else "general"
        counts = {key: sum(group(m) == key for m in st.library) for key in ("general", "favorites", "characters", "qq")}
        counts["automatic"] = sum(group(m) == "general" and m.get("retention_class") not in {"external", "pinned"} for m in st.library)
        items = [m for m in st.library if st._match(m, q=q, category=category, favorite_only=favorite_only)
                 and (not library or group(m) == library)
                 and (not character or m.get("character") == character)]
        sort_keys = {
            "least_used": lambda m: (m.get("use_count", 0), m.get("created_at", 0), m["hash"]),
            "oldest": lambda m: (m.get("created_at", 0), m["hash"]),
            "most_used": lambda m: (m.get("use_count", 0), m.get("last_used_at", 0)),
            "recent_used": lambda m: (m.get("last_used_at", 0), m.get("use_count", 0)),
        }
        if sort_order in sort_keys:
            items.sort(key=sort_keys[sort_order], reverse=(sort_order not in {"oldest", "least_used"}))
        else:
            items.sort(key=lambda m: (m.get("created_at", 0), m["hash"]), reverse=True)

        total = len(items)
        paged = items[(page - 1) * page_size : (page - 1) * page_size + page_size]
        return {
            "success": True,
            "total": total,
            "page": page,
            "size": page_size,
            "images": [self._library_view(m) for m in paged],
            "categories": st._categories_list([m for m in st.library if not library or group(m) == library]),
            "characters": st.characters,
            "favorite_count": sum(1 for m in st.library if m.get("is_favorite")),
            "libraries": counts,
            "automatic_limit": 100,
        }

    @staticmethod
    def _library_view(item: dict) -> dict:
        """与 plugin_api._build_image_item 对齐：is_favorite 输出 bool。"""
        view = dict(item)
        view["is_favorite"] = bool(view.get("is_favorite"))
        return view

    def api_thumbnail(self, request, payload):
        img_hash = request.query.get("hash", "").strip()
        size = int(request.query.get("size", 300))
        item = next((m for m in self.state.library if m["hash"] == img_hash), None)
        if item is None:
            item = next((m for m in self.state.pending if m["hash"] == img_hash), None)
        if item is None:
            return {"success": False, "error": "图片未找到"}
        return {"success": True, "hash": img_hash, "url": to_data_url(self._png_for(item, min(max(size, 32), 600)))}

    def api_image_data(self, request, payload):
        img_hash = request.query.get("hash", "").strip()
        item = next((m for m in self.state.library + self.state.pending if m["hash"] == img_hash), None)
        if item is None:
            return {"success": False, "error": "图片未找到"}
        return {"success": True, "hash": img_hash, "url": to_data_url(self._png_for(item, 480))}

    def api_characters_personas(self, request, payload):
        if request.method == "POST":
            if "isolation" in payload:
                self.state.persona_isolation = payload["isolation"]
            else:
                self.state.persona_mapping[payload["persona_id"]] = payload.get("character", "")
        return {"success": True, "personas": self.state.personas, "mapping": self.state.persona_mapping,
                "isolation": self.state.persona_isolation}

    def api_emotions(self, request, payload):
        return {"success": True, "emotions": [dict(e) for e in self.state.emotions]}

    def api_categories(self, request, payload):
        if request.method == "POST":
            items = payload.get("categories")
            if not isinstance(items, list) or not items:
                return {"success": False, "error": "分类列表无效"}
            normalized = []
            keys = set()
            names = set()
            for item in items:
                key = str((item or {}).get("key", "")).strip().lower()
                name = str((item or {}).get("name", "")).strip()[:40]
                if not re.fullmatch(r"[a-z][a-z0-9_-]{0,47}", key):
                    return {"success": False, "error": "分类 key 无效"}
                if key in {"con", "prn", "aux", "nul", "other", "unknown"} or re.fullmatch(r"(?:com|lpt)[1-9]", key):
                    return {"success": False, "error": "分类 key 是保留名称"}
                if key in keys or (name and name.casefold() in names):
                    return {"success": False, "error": "分类 key 或显示名称重复"}
                keys.add(key)
                if name:
                    names.add(name.casefold())
                normalized.append({"key": key, "name": name or key, "desc": str(item.get("desc", "")).strip()[:200]})
            self.state.emotions = normalized
            return {"success": True, "categories": [item["key"] for item in normalized]}
        return {"success": True, "categories": self.state._categories_list(self.state.library)}

    def api_categories_delete(self, request, payload):
        key = str(payload.get("key") or payload.get("category") or "").strip()
        if not key:
            return {"success": False, "error": "缺少分类 key"}
        if any(m["category"] == key for m in self.state.library):
            return {"success": False, "error": "分类下仍有表情包，无法删除"}
        self.state.emotions = [item for item in self.state.emotions if item["key"] != key]
        return {"success": True}

    def api_pending(self, request, payload):
        st = self.state
        page = max(1, int(request.query.get("page", 1)))
        page_size = max(1, min(int(request.query.get("size", 24)), 200))
        q = str(request.query.get("q", "")).lower().strip()
        category = str(request.query.get("category", "") or "")
        items = [m for m in st.pending if st._match(m, q=q, category=category, favorite_only=False)]
        items.sort(key=lambda m: m.get("created_at", 0), reverse=True)
        total = len(items)
        paged = items[(page - 1) * page_size : (page - 1) * page_size + page_size]
        return {
            "success": True,
            "images": [dict(m) for m in paged],
            "total": total,
            "category_total": len(st.pending),
            "categories": st._categories_list(st.pending),
        }

    def api_pending_stats(self, request, payload):
        pending = len(self.state.pending)
        return {
            "success": True,
            "stats": {"pending": pending, "capacity": PENDING_CAPACITY, "paused": pending >= PENDING_CAPACITY},
        }

    def api_storage_scan(self, request, payload):
        orphan = max(0, (len(self.state.library) // 7) % 5)
        return {
            "success": True,
            "stale_index": {"count": 0, "bytes": 0, "samples": []},
            "orphan_files": {"count": orphan, "bytes": orphan * 4096, "samples": []},
            "thumb_cache": {"count": len(self._png_cache), "bytes": sum(len(v) for v in self._png_cache.values()), "samples": []},
            "temp_files": {"count": 1, "bytes": 1024, "samples": []},
            "raw_files": {"count": 0, "bytes": 0, "samples": []},
        }

    def api_images_batch_upload_status(self, request, payload):
        task_id = request.query.get("task_id", "")
        task = self.state.batch_tasks.get(task_id)
        if not task:
            return {"success": False, "error": "任务不存在"}
        return {"success": True, **task}

    # ── POST handlers ─────────────────────────────────────────

    def _resolve_ids(self, payload: dict) -> list[int]:
        raw = payload.get("ids")
        if raw is None:
            single = payload.get("id")
            raw = [single] if single is not None else []
        if not isinstance(raw, list):
            raw = []
        return sorted({int(i) for i in raw if i is not None})

    def _approve_one(self, pending_id: int) -> tuple[bool, str]:
        st = self.state
        idx = next((i for i, m in enumerate(st.pending) if m["id"] == pending_id), -1)
        if idx < 0:
            return False, "pending not found"
        row = st.pending.pop(idx)
        if not any(e["key"] == row["category"] for e in EMOTIONS):
            st.pending.insert(idx, row)
            return False, f"invalid category: {row['category']!r}"
        item = st._new_library_item(**{k: row[k] for k in (
            "hash", "category", "tags", "desc", "scenes", "scope_mode", "origin_target", "add_method"
        )})
        item["reviewed_at"] = int(time.time())
        st.library.append(item)
        return True, ""

    def api_pending_approve(self, request, payload):
        ids = self._resolve_ids(payload)
        if not ids:
            return {"success": False, "error": "缺少 id/ids"}
        approved, errors = 0, []
        for pid in ids:
            ok, msg = self._approve_one(pid)
            if ok:
                approved += 1
            elif msg != "pending not found":
                errors.append(f"id={pid}: {msg}")
        return {"success": approved > 0, "approved": approved, "errors": errors}

    def api_pending_reject(self, request, payload):
        ids = self._resolve_ids(payload)
        if not ids:
            return {"success": False, "error": "缺少 id/ids"}
        blacklist = bool(payload.get("blacklist"))
        removed = [m for m in self.state.pending if m["id"] in set(ids)]
        self.state.pending = [m for m in self.state.pending if m["id"] not in set(ids)]
        blacklisted = 0
        if blacklist:
            for m in removed:
                self.state.blacklist.add(m["hash"])
                blacklisted += 1
        return {"success": True, "deleted": len(removed), "blacklisted": blacklisted}

    def api_pending_update(self, request, payload):
        try:
            pid = int(payload.get("id") or 0)
        except (TypeError, ValueError):
            pid = 0
        item = next((m for m in self.state.pending if m["id"] == pid), None)
        if item is None:
            return {"success": False, "error": "pending 不存在"}
        fields = {}
        valid_cats = {e["key"] for e in EMOTIONS}
        if "category" in payload:
            cat = str(payload.get("category") or "").strip()
            if cat and cat not in valid_cats:
                return {"success": False, "error": f"分类无效: {cat!r}"}
            if cat:
                fields["category"] = cat
        if "desc" in payload:
            fields["desc"] = str(payload.get("desc") or "").strip()
        if "scope_mode" in payload:
            fields["scope_mode"] = str(payload.get("scope_mode") or "public").strip()
        for field in ("tags", "scenes"):
            if field in payload:
                raw = payload.get(field)
                if isinstance(raw, list):
                    fields[field] = [str(t).strip() for t in raw if str(t or "").strip()]
                else:
                    fields[field] = [t.strip() for t in str(raw or "").split(",") if t.strip()]
        if not fields:
            return {"success": False, "error": "没有可更新字段"}
        item.update(fields)
        return {"success": True, "item": dict(item)}

    def _find_library_item(self, img_hash: str) -> dict | None:
        return next((m for m in self.state.library if m["hash"] == img_hash), None)

    def api_images_update(self, request, payload):
        img_hash = str(payload.get("hash") or "").strip()
        if not img_hash:
            return {"success": False, "error": "缺少 hash"}
        item = self._find_library_item(img_hash)
        if item is None:
            return {"success": False, "error": "Image not found"}
        if payload.get("category") is not None and payload["category"] != item["category"]:
            new_cat = str(payload["category"]).strip()
            if new_cat:
                item["category"] = new_cat
        if payload.get("tags") is not None:
            tags = payload["tags"]
            item["tags"] = (
                [t.strip() for t in tags.split(",") if t.strip()]
                if isinstance(tags, str)
                else [str(t).strip() for t in tags if str(t).strip()]
            )
        if payload.get("desc") is not None:
            item["desc"] = str(payload["desc"])
        if payload.get("overlay_text") is not None:
            item["overlay_text"] = str(payload["overlay_text"] or "")
        if payload.get("emotions") is not None:
            raw_emotions = payload["emotions"]
            item["emotions"] = (
                [str(value).strip() for value in raw_emotions if str(value).strip()]
                if isinstance(raw_emotions, list)
                else [value.strip() for value in str(raw_emotions).split(",") if value.strip()]
            )
        if payload.get("scenes", payload.get("scene")) is not None:
            raw = payload.get("scenes", payload.get("scene"))
            parts = raw if isinstance(raw, list) else str(raw).replace("，", ",").replace("、", ",").split(",")
            item["scenes"] = [p.strip() for p in parts if str(p).strip()]
        scope = str(payload.get("scope_mode") or "").strip().lower()
        if scope:
            if scope == "local" and not str(item.get("origin_target", "")).strip():
                return {"success": False, "error": "Origin target missing"}
            item["scope_mode"] = "local" if scope == "local" else "public"
        if payload.get("character") is not None:
            item["character"] = str(payload["character"] or "")
        if payload.get("is_favorite") is not None:
            item["is_favorite"] = 1 if payload["is_favorite"] else 0
        return {"success": True}

    def api_images_delete(self, request, payload):
        img_hash = str(payload.get("hash") or "").strip()
        if not img_hash:
            return {"success": False, "error": "缺少 hash"}
        before = len(self.state.library)
        self.state.library = [m for m in self.state.library if m["hash"] != img_hash]
        count = before - len(self.state.library)
        if not count:
            return {"success": False, "error": "图片未找到"}
        if payload.get("blacklist"):
            self.state.blacklist.add(img_hash)
        return {"success": True, "count": count}

    def api_images_batch_delete(self, request, payload):
        hashes = set(payload.get("hashes") or [])
        before = len(self.state.library)
        self.state.library = [m for m in self.state.library if m["hash"] not in hashes]
        return {"success": True, "count": before - len(self.state.library)}

    def api_images_batch_move(self, request, payload):
        hashes = set(payload.get("hashes") or [])
        category = str(payload.get("category") or "").strip()
        if not category:
            return {"success": False, "error": "缺少目标分类"}
        moved = 0
        for m in self.state.library:
            if m["hash"] in hashes:
                m["category"] = category
                moved += 1
        return {"success": True, "count": moved}

    def api_images_batch_scope(self, request, payload):
        hashes = set(payload.get("hashes") or [])
        scope = "local" if str(payload.get("scope_mode", "")).lower() == "local" else "public"
        count, skipped = 0, 0
        for m in self.state.library:
            if m["hash"] in hashes:
                if scope == "local" and not str(m.get("origin_target", "")).strip():
                    skipped += 1
                    continue
                m["scope_mode"] = scope
                count += 1
        return {"success": True, "count": count, "skipped": skipped}

    def api_images_batch_favorite(self, request, payload):
        hashes = set(payload.get("hashes") or [])
        fav = 1 if payload.get("favorite") else 0
        count = 0
        for m in self.state.library:
            if m["hash"] in hashes:
                m["is_favorite"] = fav
                count += 1
        return {"success": True, "count": count}

    def api_images_scope_repair(self, request, payload):
        hashes = set(payload.get("hashes") or [])
        origin_target = str(payload.get("origin_target") or "").strip()
        scope_mode = "local" if str(payload.get("scope_mode", "")).lower() == "local" else "public"
        if not origin_target:
            return {"success": False, "error": "缺少 origin_target"}
        count = 0
        for m in self.state.library:
            if m["hash"] in hashes and (not payload.get("only_missing") or not m.get("origin_target")):
                m["origin_target"] = origin_target
                m["scope_mode"] = scope_mode
                count += 1
        return {"success": True, "count": count}

    def _parse_upload_meta(self, source: dict) -> dict:
        category = str(source.get("category", source.get("emotion", "")) or "").strip()
        tags_raw = source.get("tags", [])
        if isinstance(tags_raw, str):
            tags = [t.strip() for t in tags_raw.split(",") if t.strip()]
        elif isinstance(tags_raw, list):
            tags = [str(t).strip() for t in tags_raw if str(t).strip()]
        else:
            tags = []
        scenes_raw = source.get("scenes", source.get("scene"))
        if isinstance(scenes_raw, list):
            scenes = [str(s).strip() for s in scenes_raw if str(s).strip()]
        else:
            scenes = [s.strip() for s in str(scenes_raw or "").replace("，", ",").replace("、", ",").split(",") if s.strip()]
        return {"category": category or "unknown", "tags": tags, "desc": str(source.get("desc", "") or ""), "scenes": scenes}

    def _store_upload(self, content: bytes, filename: str, meta: dict) -> dict:
        import hashlib

        img_hash = hashlib.md5(content).hexdigest()[:16]
        existing = self._find_library_item(img_hash)
        if existing:
            return {"hash": img_hash, "category": existing["category"], "duplicate": True}
        item = self.state._new_library_item(hash=img_hash, category=meta["category"], tags=meta["tags"], desc=meta["desc"], scenes=meta["scenes"], add_method="webui_upload")
        item["bytes"] = len(content)
        self.state.library.append(item)
        return {"hash": img_hash, "category": meta["category"]}

    async def api_images_upload(self, request, payload):
        files = payload.pop("_multipart_files", None)
        if files:
            _, file_field = files[0]
            content = file_field.file.read()
            filename = file_field.filename or "upload.png"
        else:
            b64 = str(payload.get("base64", ""))
            if not b64:
                return {"success": False, "error": "没有上传文件"}
            raw = b64.split(",", 1)[1] if "," in b64 else b64
            try:
                content = base64.b64decode(raw)
            except Exception:
                return {"success": False, "error": "图片数据无效"}
            filename = str(payload.get("filename", "upload.png"))
        if not content:
            return {"success": False, "error": "文件内容为空"}
        image = self._store_upload(content, filename, self._parse_upload_meta(payload))
        return {"success": True, "image": image, "hash": image["hash"]}

    async def api_images_batch_upload(self, request, payload):
        entries: list[tuple[bytes, str]] = []
        files = payload.pop("_multipart_files", None)
        if files:
            for _, field in files:
                entries.append((field.file.read(), field.filename or "batch.png"))
        else:
            for entry in payload.get("_files") or []:
                raw = str(entry.get("base64", "")).split(",", 1)[-1]
                try:
                    entries.append((base64.b64decode(raw), str(entry.get("name", "batch.png"))))
                except Exception:
                    continue
        auto_analyze = str(payload.get("auto_analyze", "false")).lower() == "true"
        character = str(payload.get("character") or "").strip()
        task_id = uuid.uuid4().hex[:12]
        success_count = failed_count = 0
        for content, filename in entries:
            try:
                meta = self._parse_upload_meta(payload)
                if auto_analyze:
                    if not meta["desc"]:
                        meta["desc"] = "[mock VLM] 入库自动语义化"
                    if not meta["tags"]:
                        meta["tags"] = ["自动语义化"]
                    if not meta["scenes"]:
                        meta["scenes"] = ["日常聊天"]
                    if meta["category"] == "unknown":
                        meta["category"] = "happy"
                stored = self._store_upload(content, filename, meta)
                if character:
                    item = self._find_library_item(stored["hash"])
                    if item is not None:
                        item["character"] = character
                success_count += 1
            except Exception:
                failed_count += 1
        total = len(entries)
        self.state.batch_tasks[task_id] = {
            "status": "completed" if failed_count == 0 else ("failed" if success_count == 0 else "completed"),
            "processed": total,
            "total": total,
            "success_count": success_count,
            "failed_count": failed_count,
            "updated_at": int(time.time()),
        }
        return {"success": True, "task_id": task_id, "total": total}

    def api_images_reanalyze_missing(self, request, payload):
        st = self.state
        library = str(request.query.get("library", "") or "").strip()
        category = str(request.query.get("category", "") or "").strip()
        character = str(request.query.get("character", "") or "").strip()
        favorite_only = str(request.query.get("favorite_only", "false")).lower() == "true"

        def group(item):
            if item.get("source") == "qq_fav":
                return "qq"
            return "favorites" if item.get("is_favorite") else "characters" if item.get("character") else "general"

        def match_char(item):
            if not character:
                return True
            if character == "__none__":
                return not item.get("character")
            return item.get("character") == character

        missing = [
            item["hash"]
            for item in st.library
            if (not str(item.get("desc") or "").strip() or (not item.get("tags") and not item.get("scenes")))
            and st._match(item, q="", category=category, favorite_only=favorite_only)
            and (not library or group(item) == library)
            and match_char(item)
        ]
        return {
            "success": True,
            "missing": {
                "hashes": missing[:500],
                "total_missing": len(missing),
                "max_images": 500,
                "scope": {
                    "library": library,
                    "category": category,
                    "character": character,
                    "favorite_only": favorite_only,
                },
            },
        }

    def api_images_reanalyze(self, request, payload):
        if self.reanalysis_job and (self.reanalysis_job["status"] == "running" or self.reanalysis_job["pending"]):
            return {"success": False, "error": "已有任务运行中", "task": self.reanalysis_job}
        self.reanalysis_hashes = list(dict.fromkeys(payload.get("hashes", [])))
        self.reanalysis_results = {}
        self.reanalysis_job = {
            "id": uuid.uuid4().hex, "status": "running", "total": len(self.reanalysis_hashes),
            "processed": 0, "succeeded": 0, "failed": 0, "skipped": 0,
            "pending": 0, "saved": 0, "discarded": 0, "results": [],
            "concurrency": 2, "fill_empty_only": bool(payload.get("fill_empty_only")),
            "current": "", "errors": [], "created_at": time.time(),
        }
        return {"success": True, "task": self.reanalysis_job}

    def api_images_reanalyze_status(self, request, payload):
        job = self.reanalysis_job
        if job and job["status"] == "running":
            count = min(job["total"], int((time.time() - job["created_at"]) / 2))
            for image_hash in self.reanalysis_hashes[job["processed"]:count]:
                item = next((item for item in self.state.library if item["hash"] == image_hash), None)
                if item:
                    draft = {
                        "hash": image_hash, "name": item.get("original_name") or image_hash,
                        "status": "ready",
                        "before": {key: item.get(key) for key in ("desc", "tags", "scenes", "emotions", "overlay_text")},
                        "after": dict(desc="[mock VLM] 重新分析完成", tags=["重新分析"], scenes=["聊天"], emotions=["happy"], overlay_text="AI"),
                    }
                    self.reanalysis_results[image_hash] = draft
                    job["results"].append({key: draft[key] for key in ("hash", "name", "status")})
                    job["pending"] += 1
                    job["succeeded"] += 1
                else:
                    job["skipped"] += 1
                    job["errors"].append({"hash": image_hash, "status": "skipped", "error": "图片已删除"})
            job["processed"] = count
            if count == job["total"]:
                job["status"] = "completed"
        return {"success": True, "task": job}

    def api_images_reanalyze_result(self, request, payload):
        if not self.reanalysis_job or request.query.get("task_id") != self.reanalysis_job["id"]:
            return {"success": False, "error": "任务不存在"}
        return {"success": True, "result": self.reanalysis_results[request.query["hash"]]}

    def api_images_reanalyze_review(self, request, payload):
        job = self.reanalysis_job
        if not job or payload.get("task_id") != job["id"]:
            return {"success": False, "error": "任务不存在"}
        if payload.get("all"):
            for draft in self.reanalysis_results.values():
                if draft["status"] != "ready":
                    continue
                if payload["decision"] == "save":
                    item = next((i for i in self.state.library if i["hash"] == draft["hash"]), None)
                    if item:
                        item.update(draft["after"])
                    draft["status"] = "saved"
                    job["saved"] += 1
                else:
                    draft["status"] = "discarded"
                    job["discarded"] += 1
                job["pending"] -= 1
            for summary in job["results"]:
                summary["status"] = self.reanalysis_results[summary["hash"]]["status"]
            return {"success": True, "task": job}
        draft = self.reanalysis_results[payload["hash"]]
        if draft["status"] != "ready":
            return {"success": False, "error": "结果已处理"}
        if payload["decision"] == "save":
            item = next(item for item in self.state.library if item["hash"] == draft["hash"])
            item.update(draft["after"])
            draft["status"] = "saved"
            job["saved"] += 1
        else:
            draft["status"] = "discarded"
            job["discarded"] += 1
        job["pending"] -= 1
        for summary in job["results"]:
            if summary["hash"] == draft["hash"]:
                summary["status"] = draft["status"]
        return {"success": True, "task": job}

    def api_images_reanalyze_cancel(self, request, payload):
        if not self.reanalysis_job or payload.get("task_id") != self.reanalysis_job["id"]:
            return {"success": False, "error": "任务不存在"}
        self.reanalysis_job["status"] = "cancelled"
        return {"success": True, "task": self.reanalysis_job}

    def api_analyze(self, request, payload):
        emotion = EMOTIONS[int(time.time()) % len(EMOTIONS)]
        return {
            "success": True,
            "category": emotion["key"],
            "tags": [emotion["name"], "AI分析"],
            "desc": f"[mock VLM 分析] 看起来很「{emotion['name']}」",
            "scenes": ["聊天"],
            "overlay_text": "AI",
            "emotions": [emotion["key"]],
        }

    def api_storage_cleanup(self, request, payload):
        removed_thumbs = len(self._png_cache)
        self._png_cache.clear()
        return {
            "success": True,
            "removed": {"stale_index": 0, "orphan_files": 0, "thumb_cache": removed_thumbs, "temp_files": 1},
        }

    # ── 启动 ──────────────────────────────────────────────────

    def run(self) -> None:
        print("\n" + "=" * 56)
        print("  表情包小偷 WebUI 预览服务器 (pages/dashboard)")
        print(f"  预览地址: http://{self.host}:{self.port}/")
        print(f"  库内表情: {len(self.state.library)}  待审核: {len(self.state.pending)}")
        print("=" * 56 + "\n")
        web.run_app(self.app, host=self.host, port=self.port, print=None)


def create_app(state: PreviewState | None = None) -> web.Application:
    """供 pytest / aiohttp test_utils 使用。"""
    return PreviewServer(state=state).app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="表情包小偷 WebUI 预览测试服务器")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--no-seed", action="store_true", help="不生成种子数据")
    args = parser.parse_args()
    server = PreviewServer(state=PreviewState(seed=not args.no_seed), host=args.host, port=args.port)
    server.run()
