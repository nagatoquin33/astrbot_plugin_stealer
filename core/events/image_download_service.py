"""图片下载服务：负责 HTTP 下载、连接池管理和超时处理。"""

import asyncio
import base64
import os
import shutil
import tempfile
from contextlib import suppress
from typing import Any

import aiohttp

from astrbot.api import logger


class ImageDownloadService:
    """基于 aiohttp 的图片下载服务，复用连接池。"""

    ALLOWED_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"})
    HTTP_TIMEOUT_SECONDS = 30
    MAX_BYTES = 25 * 1024 * 1024
    HTTP_CONNECTOR_LIMIT = 10
    HTTP_CONNECTOR_LIMIT_PER_HOST = 5
    HTTP_DNS_CACHE_SECONDS = 300

    def __init__(self, plugin_instance: Any = None):
        self.plugin = plugin_instance
        self._aiohttp_session: aiohttp.ClientSession | None = None

    async def get_session(self) -> aiohttp.ClientSession:
        """获取或创建共享的 aiohttp session。"""
        if self._aiohttp_session is None or self._aiohttp_session.closed:
            connector = aiohttp.TCPConnector(
                limit=self.HTTP_CONNECTOR_LIMIT,
                limit_per_host=self.HTTP_CONNECTOR_LIMIT_PER_HOST,
                ttl_dns_cache=self.HTTP_DNS_CACHE_SECONDS,
                use_dns_cache=True,
            )
            timeout = aiohttp.ClientTimeout(total=self.HTTP_TIMEOUT_SECONDS)
            self._aiohttp_session = aiohttp.ClientSession(
                connector=connector,
                timeout=timeout,
            )
        return self._aiohttp_session

    async def close(self) -> None:
        """关闭共享的 aiohttp session。"""
        if self._aiohttp_session and not self._aiohttp_session.closed:
            await self._aiohttp_session.close()
            self._aiohttp_session = None

    def build_headers(self) -> dict[str, str]:
        """返回空的下载请求头，避免向图片地址发送平台认证信息。
        """
        return {}

    @staticmethod
    def detect_file_type(content_type: str, content: bytes) -> tuple[str, bool]:
        content_type = str(content_type or "").lower()
        is_gif = "gif" in content_type or content[:6] in (b"GIF89a", b"GIF87a")
        if is_gif:
            return ".gif", True
        if "png" in content_type or content[:8] == b"\x89PNG\r\n\x1a\n":
            return ".png", False
        if "webp" in content_type or (
            content[:4] == b"RIFF" and content[8:12] == b"WEBP"
        ):
            return ".webp", False
        if "jpeg" in content_type or "jpg" in content_type or content[:2] == b"\xff\xd8":
            return ".jpg", False
        if "bmp" in content_type or content[:2] == b"BM":
            return ".bmp", False
        return ".jpg", False

    @classmethod
    def detect_local_file_type(cls, file_path: str) -> tuple[str, bool]:
        """按本地文件魔数检测扩展名，并保留未知格式的原始后缀。"""
        with open(file_path, "rb") as handle:
            header = handle.read(12)
        ext, is_gif = cls.detect_file_type("", header)
        known = (
            header[:6] in (b"GIF89a", b"GIF87a")
            or header[:8] == b"\x89PNG\r\n\x1a\n"
            or (header[:4] == b"RIFF" and header[8:12] == b"WEBP")
            or header[:2] == b"\xff\xd8"
            or header[:2] == b"BM"
        )
        if not known:
            original_ext = os.path.splitext(file_path)[1].lower()
            if original_ext in cls.ALLOWED_IMAGE_EXTS:
                ext = original_ext
        return ext, is_gif

    @classmethod
    def _write_temp_image(cls, content_type: str, content: bytes) -> tuple[str, bool]:
        ext, is_gif = cls.detect_file_type(content_type, content)
        temp_fd, temp_path = tempfile.mkstemp(suffix=ext)
        try:
            with os.fdopen(temp_fd, "wb") as handle:
                handle.write(content)
        except OSError:
            with suppress(OSError):
                os.unlink(temp_path)
            raise
        return temp_path, is_gif

    @classmethod
    def save_embedded_image_to_temp(cls, media_ref: str) -> tuple[str | None, bool]:
        """Decode an AstrBot Image.fromBase64 reference into a plugin-owned file."""
        if not isinstance(media_ref, str) or not media_ref.startswith("base64://"):
            return None, False
        try:
            if len(media_ref) - len("base64://") > 4 * ((cls.MAX_BYTES + 2) // 3):
                return None, False
            content = base64.b64decode(media_ref.removeprefix("base64://"), validate=True)
            if content and len(content) <= cls.MAX_BYTES:
                return cls._write_temp_image("", content)
        except (OSError, ValueError):
            logger.warning("[Stealer] 无法读取或暂存内嵌图片")
        return None, False

    async def download_to_temp(
        self, url: str, *, log_download: bool = False, allow_redirects: bool = True
    ) -> tuple[str | None, bool]:
        """从 URL 下载文件到临时文件。

        Returns:
            tuple[str | None, bool]: (临时文件路径, 是否为GIF动图)，失败返回 (None, False)
        """
        if not url or not isinstance(url, str):
            return None, False

        try:
            session = await self.get_session()
            async with session.get(
                url,
                headers=self.build_headers(),
                allow_redirects=allow_redirects,
                timeout=aiohttp.ClientTimeout(total=self.HTTP_TIMEOUT_SECONDS),
            ) as resp:
                if resp.status != 200:
                    logger.warning(f"下载图片失败: HTTP {resp.status}")
                    return None, False

                content_type = resp.headers.get("Content-Type", "").lower()
                content = bytearray()
                async for chunk in resp.content.iter_chunked(65536):
                    if len(content) + len(chunk) > self.MAX_BYTES:
                        logger.warning("图片超过下载大小限制")
                        return None, False
                    content.extend(chunk)
                if not content:
                    return None, False
                temp_path, is_gif = await asyncio.to_thread(self._write_temp_image, content_type, content)
                if log_download:
                    logger.debug(
                        f"已下载原始图片: {temp_path} ({len(content)} bytes, "
                        f"type={content_type}, is_gif={is_gif})"
                    )
                return temp_path, is_gif
        except asyncio.TimeoutError:
            logger.warning("下载图片超时")
            return None, False
        except Exception as e:
            logger.warning(f"下载图片失败: {e}")
            return None, False

    async def download_original_image(self, img: Any) -> tuple[str | None, bool]:
        """下载原始图片文件。

        优先从图片组件的本地路径复制出插件自有临时文件，
        仅对远程 HTTP URL 发起下载请求。调用方会把返回路径作为临时文件
        移动或删除，因此不能直接返回由 AstrBot 事件生命周期管理的原路径。

        Args:
            img: 图片组件

        Returns:
            tuple[str | None, bool]: (临时文件路径, 是否为GIF动图)，失败返回 (None, False)
        """
        img_url = getattr(img, "url", "") or ""
        img_file = getattr(img, "file", "") or ""
        img_path = getattr(img, "path", "") or ""

        # 检查是否已经是本地文件路径
        for candidate in (img_path, img_file, img_url):
            if candidate and not str(candidate).startswith("base64://") and os.path.exists(candidate):
                try:
                    ext, is_gif = self.detect_local_file_type(candidate)
                except OSError:
                    logger.warning(f"无法读取本地图片文件: {candidate}")
                    continue
                temp_fd, temp_path = tempfile.mkstemp(suffix=ext)
                os.close(temp_fd)
                try:
                    await asyncio.to_thread(shutil.copyfile, candidate, temp_path)
                except asyncio.CancelledError:
                    try:
                        os.unlink(temp_path)
                    except OSError:
                        pass
                    raise
                except OSError as e:
                    try:
                        os.unlink(temp_path)
                    except OSError:
                        pass
                    logger.warning(f"复制本地图片失败: {candidate}, {e}")
                    continue
                logger.debug(
                    f"已复制本地图片到插件临时文件: {candidate} -> {temp_path} "
                    f"(is_gif={is_gif})"
                )
                return temp_path, is_gif

        # 飞书等适配器可能已经把图片下载到消息组件中。
        url = img_url or img_file
        if isinstance(url, str) and url.startswith("base64://"):
            return await asyncio.to_thread(self.save_embedded_image_to_temp, url)
        return await self.download_to_temp(url, log_download=True)

    async def download_url_to_temp(self, url: str) -> tuple[str | None, bool]:
        """从 URL 下载文件到临时文件，返回 (temp_path, is_gif)。"""
        return await self.download_to_temp(url)
