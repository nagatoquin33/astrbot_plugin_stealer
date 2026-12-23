"""官机 Markdown 素材直传，预签名请求不携带机器人凭据。"""
import asyncio
import hashlib
import mimetypes
from pathlib import Path

import aiohttp


async def upload(event, db, path):
    from botpy.http import Route
    path = Path(path)
    mime = mimetypes.guess_type(path.name)[0]
    if mime not in {"image/png", "image/jpeg", "image/gif", "image/webp"} or path.stat().st_size > 10485760:
        raise ValueError("素材格式或大小超限")
    data = await asyncio.to_thread(path.read_bytes)
    key = f"markdown:{event.get_self_id()}"
    digest = hashlib.sha256(data).hexdigest()
    cached = await asyncio.to_thread(db.cached_media, key, digest)
    if cached:
        return cached
    request = event.bot.api._http.request
    md5 = hashlib.md5(data).hexdigest()
    info = await request(Route("POST", "/v2/media-images/prepare"), json={
        "file_name": path.name, "file_size": len(data), "content_type": mime,
        "md5": md5, "sha1": hashlib.sha1(data).hexdigest()})
    url = info["presigned_url"]
    if not url.startswith("https://"):
        raise ValueError("无效素材上传地址")
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30)) as client:
        async with client.put(url, data=data, headers={"Content-Type": mime}, allow_redirects=False) as resp:
            resp.raise_for_status()
            etag = resp.headers.get("ETag", md5).strip('"')
    done = await request(Route("POST", "/v2/media-images/complete"),
                         json={"upload_id": info["upload_id"], "md5": etag})
    ref = done["url"]
    if not ref.startswith("qqbot-media://image/"):
        raise ValueError("无效素材引用")
    # 素材额度有限，缺失有效期时只在一天内复用。明确返回的短有效期仍按原值处理。
    try:
        ttl = int(done.get("ttl"))
    except (TypeError, ValueError):
        ttl = 86400
    await asyncio.to_thread(db.cache_media, key, digest, ref, ttl)
    return ref
