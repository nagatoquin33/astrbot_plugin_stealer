"""
为 pytest 提供共享的 AstrBot API 替身和隔离的测试目录。
"""

import sys
import tempfile
from itertools import count

import pytest
import types
from pathlib import Path

sys.modules.setdefault("tests.conftest", sys.modules[__name__])

# 确保项目路径可用
sys.path.insert(0, str(Path(__file__).parent.parent))


# 定义测试共用的 AstrBot API 替身。
class _SharedImage:
    """所有测试共享的 Image stub 类"""

    @classmethod
    def fromBase64(cls, value):
        return f"b64:{value}"

    async def convert_to_file_path(self):
        return ""


class _SharedPlain:
    """所有测试共享的 Plain stub 类"""

    def __init__(self, text: str = ""):
        self.text = text


class _SharedMessageChain(list):
    """所有测试共享的 MessageChain stub 类"""
    pass


class _SharedAstrMessageEvent:
    """所有测试共享的 AstrMessageEvent stub 类"""
    pass


def _install_compatible_stubs() -> None:
    """安装兼容所有测试的 astrbot API stubs"""
    logger = types.SimpleNamespace(
        info=lambda *args, **kwargs: None,
        debug=lambda *args, **kwargs: None,
        warning=lambda *args, **kwargs: None,
        error=lambda *args, **kwargs: None,
    )

    # 创建模块
    astrbot_module = types.ModuleType("astrbot")
    astrbot_module.__path__ = []
    api_module = types.ModuleType("astrbot.api")
    api_module.__path__ = []
    event_module = types.ModuleType("astrbot.api.event")
    event_module.__path__ = []
    event_filter_module = types.ModuleType("astrbot.api.event.filter")
    message_components_module = types.ModuleType("astrbot.api.message_components")
    star_module = types.ModuleType("astrbot.api.star")
    agents_module = types.ModuleType("astrbot.api.agents")
    web_module = types.ModuleType("astrbot.api.web")

    # 设置属性
    api_module.logger = logger
    api_module.AstrBotConfig = object

    event_module.AstrMessageEvent = _SharedAstrMessageEvent
    event_module.MessageChain = _SharedMessageChain

    # filter stub
    def _decorator(*args, **kwargs):
        def wrapper(func):
            return func
        return wrapper

    class _CommandGroup:
        def __call__(self, func):
            return self

        def command(self, *args, **kwargs):
            return _decorator(*args, **kwargs)

    filter_stub = types.SimpleNamespace(
        on_astrbot_loaded=_decorator,
        on_platform_loaded=_decorator,
        on_decorating_result=_decorator,
        on_llm_response=_decorator,
        on_llm_tool_respond=_decorator,
        command_group=lambda *args, **kwargs: _CommandGroup(),
        permission_type=_decorator,
        llm_tool=_decorator,
        event_message_type=_decorator,
        platform_adapter_type=_decorator,
    )
    event_module.filter = filter_stub

    event_filter_module.EventMessageType = types.SimpleNamespace(ALL="ALL")
    event_filter_module.PermissionType = types.SimpleNamespace(ADMIN="ADMIN")
    event_filter_module.PlatformAdapterType = types.SimpleNamespace(ALL="ALL")

    # 使用共享的 stubs 类
    message_components_module.Image = _SharedImage
    message_components_module.Plain = _SharedPlain

    class Star:
        def __init__(self, context=None):
            self.context = context

    star_module.Context = object
    star_module.Star = Star
    star_module.StarTools = types.SimpleNamespace(
        get_data_dir=lambda name: Path(tempfile.gettempdir()) / "astrbot_test" / name
    )

    # 创建 astrbot.core.agent.message stub
    agent_message_module = types.ModuleType("astrbot.core.agent.message")
    agent_message_module.TextPart = object
    sys.modules["astrbot.core"] = types.ModuleType("astrbot.core")
    sys.modules["astrbot.core.agent"] = types.ModuleType("astrbot.core.agent")
    sys.modules["astrbot.core.agent.message"] = agent_message_module

    # 创建 astrbot.core.message stub（meme_sender_engine 等需要）
    core_message_module = types.ModuleType("astrbot.core.message")
    sys.modules["astrbot.core.message"] = core_message_module
    core_message_event_result_module = types.ModuleType(
        "astrbot.core.message.message_event_result"
    )
    core_message_event_result_module.MessageChain = list
    sys.modules[
        "astrbot.core.message.message_event_result"
    ] = core_message_event_result_module

    # 创建 astrbot.core.agent.run_context stub（v4.26+）
    run_context_module = types.ModuleType("astrbot.core.agent.run_context")

    class _SharedContextWrapper:
        """v4.26+ LLM 工具接收 ContextWrapper，context.event 为 AstrMessageEvent。"""

        def __init__(self, event=None):
            self.context = types.SimpleNamespace(event=event)

    run_context_module.ContextWrapper = _SharedContextWrapper
    sys.modules["astrbot.core.agent.run_context"] = run_context_module
    agents_module.ContextWrapper = _SharedContextWrapper

    # 创建 astrbot.api.web（优先复用真实 v4.30 实现，无 AstrBot 环境时提供一致替身）
    try:
        from fastapi.encoders import jsonable_encoder
        from fastapi.responses import FileResponse, JSONResponse
        from starlette.datastructures import UploadFile as StarletteUploadFile
    except ImportError:
        jsonable_encoder = None
        FileResponse = None
        JSONResponse = None
        StarletteUploadFile = None

    import contextvars
    from contextlib import contextmanager

    class _PluginMultiDict:
        def __init__(self, pairs):
            self._pairs = list(pairs)

        def get(self, key, default=None, type=None):
            for k, v in reversed(self._pairs):
                if k == key:
                    if type is None:
                        return v
                    try:
                        return type(v)
                    except (TypeError, ValueError):
                        return default
            return default

        def getlist(self, key):
            return [v for k, v in self._pairs if k == key]

        def keys(self):
            return dict.fromkeys(k for k, _ in self._pairs).keys()

        def items(self):
            return [(k, self[k]) for k in self.keys()]

        def __contains__(self, key):
            return any(k == key for k, _ in self._pairs)

        def __getitem__(self, key):
            value = self.get(key)
            if value is None and key not in self:
                raise KeyError(key)
            return value

    class _PluginUploadFile:
        def __init__(self, upload_file):
            self._upload_file = upload_file
            self.filename = upload_file.filename
            self.content_type = upload_file.content_type

        async def read(self, size=-1):
            return await self._upload_file.read(size)

    class _PluginRequest:
        def __init__(self, req):
            self._request = req
            self.method = req.method
            self.path = req.url.path
            self.headers = req.headers
            self.query = _PluginMultiDict(list(req.query_params.multi_items()))
            self._form_cache = None
            self._files_cache = None

        async def json(self, default=None):
            try:
                return await self._request.json()
            except Exception:
                return default

        async def _load(self):
            if self._form_cache is not None:
                return
            form = await self._request.form()
            fp, fl = [], []
            for k, v in form.multi_items():
                if StarletteUploadFile is not None and isinstance(v, StarletteUploadFile):
                    fl.append((k, _PluginUploadFile(v)))
                else:
                    fp.append((k, v))
            self._form_cache = _PluginMultiDict(fp)
            self._files_cache = _PluginMultiDict(fl)

        async def form(self):
            await self._load()
            return self._form_cache

        async def files(self):
            await self._load()
            return self._files_cache

    _req_var = contextvars.ContextVar("test_astrbot_plugin_web_request")

    class _PluginRequestProxy:
        def _cur(self):
            return _req_var.get()

        @property
        def method(self):
            return self._cur().method

        @property
        def query(self):
            return self._cur().query

        async def json(self, default=None):
            return await self._cur().json(default=default)

        async def form(self):
            return await self._cur().form()

        async def files(self):
            return await self._cur().files()

    @contextmanager
    def _bind_request_context(req):
        token = _req_var.set(req)
        try:
            yield req
        finally:
            _req_var.reset(token)

    def _json_response(data=None, *, status_code=200, headers=None):
        if JSONResponse is not None:
            body = jsonable_encoder({} if data is None else data)
            return JSONResponse(body, status_code=status_code, headers=headers)
        return ({} if data is None else data) if status_code == 200 else (({} if data is None else data), status_code)

    def _file_response(path, *, filename=None, content_type=None, headers=None):
        if FileResponse is not None:
            return FileResponse(path, filename=filename, media_type=content_type, headers=headers)
        return str(path)

    web_module.PluginMultiDict = _PluginMultiDict
    web_module.PluginUploadFile = _PluginUploadFile
    web_module.PluginRequest = _PluginRequest
    web_module.request = _PluginRequestProxy()
    web_module.bind_request_context = _bind_request_context
    web_module.json_response = _json_response
    web_module.file_response = _file_response

    # 注册模块（强制覆盖）
    sys.modules["astrbot"] = astrbot_module
    sys.modules["astrbot.api"] = api_module
    sys.modules["astrbot.api.agents"] = agents_module
    sys.modules["astrbot.api.event"] = event_module
    sys.modules["astrbot.api.event.filter"] = event_filter_module
    sys.modules["astrbot.api.message_components"] = message_components_module
    sys.modules["astrbot.api.star"] = star_module
    sys.modules["astrbot.api.web"] = web_module

# 导出共享类供其他测试模块使用
SHARED_IMAGE_CLASS = _SharedImage
SHARED_PLAIN_CLASS = _SharedPlain
SHARED_MESSAGE_CHAIN_CLASS = _SharedMessageChain


class _ASGIResponseAdapter:
    def __init__(self, response):
        self._response = response
        self.status_code = response.status_code

    async def get_json(self):
        return self._response.json()


class _ASGITestClient:
    def __init__(self, app):
        self._app = app

    async def _request(self, method: str, url: str, **kwargs):
        import httpx

        transport = httpx.ASGITransport(app=self._app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            resp = await client.request(method, url, **kwargs)
        return _ASGIResponseAdapter(resp)

    async def get(self, url: str, **kwargs):
        return await self._request("GET", url, **kwargs)

    async def post(self, url: str, **kwargs):
        return await self._request("POST", url, **kwargs)


def make_plugin_http_client(plugin_api):
    """把 PluginAPI 挂载到真实 FastAPI 应用，绑定 astrbot.api.web 请求上下文。"""
    from fastapi import FastAPI, Request as FastAPIRequest
    from astrbot.api.web import PluginRequest, bind_request_context

    app = FastAPI()

    def register(path, handler, methods, _desc):
        def _make_endpoint(fn):
            async def endpoint(req: FastAPIRequest):
                with bind_request_context(PluginRequest(req)):
                    return await fn()

            return endpoint

        app.add_api_route(path, _make_endpoint(handler), methods=methods)

    plugin_api.register(types.SimpleNamespace(register_web_api=register))
    return _ASGITestClient(app)


# 测试收集前安装一次共享框架替身。
_install_compatible_stubs()


@pytest.fixture(autouse=True)
def isolated_plugin_data(tmp_path, monkeypatch):
    """每个配置实例使用独立临时目录，共用一套稳定的框架替身。"""
    sequence = count()
    monkeypatch.setattr(
        sys.modules["astrbot.api.star"].StarTools,
        "get_data_dir",
        lambda name: tmp_path / f"{name}-{next(sequence)}",
    )
