"""ImageMutationRoutes methods for PluginAPI."""

import asyncio
from collections import deque
import hashlib
import inspect
import uuid
from pathlib import Path
from typing import Any

from astrbot.api import logger
from astrbot.api.web import json_response, request

from ..core.db.index_manager import delete_index_paths, refresh_search_entries
from ..core.processing.library_analysis import (
    ANALYSIS_FIELDS,
    analyze_library_image,
    is_missing_semantics,
    merge_empty_fields,
)
from ..core.processing.semantic_schema import validate_emotion_labels
from ..core.util.model_requests import model_request_context
from ..core.util.safe_io import protect_file, safe_remove_file

class ImageMutationRoutes:
    # ── Upload / Update / Delete ──────────────────────────────

    @staticmethod
    async def _read_upload_bytes(upload: Any) -> bytes:
        content = upload.read()
        if inspect.isawaitable(content):
            content = await content
        return content

    async def handle_upload_image(self):
        try:
            files = await request.files()
            form = await request.form()
            file_content = None
            filename = "upload.png"
            metadata_source: dict[str, Any] = {}

            if "file" in files:
                f = files["file"]
                file_content = await self._read_upload_bytes(f)
                filename = f.filename or "upload.png"
                metadata_source = dict(form)
            else:
                data = await request.json(default={}) or {}
                b64 = data.get("base64", "")
                if not b64:
                    return json_response({"success": False, "error": "没有上传文件"})
                file_content = self._decode_base64_payload(b64)
                if file_content is None:
                    return json_response({"success": False, "error": "图片数据无效"})
                filename = data.get("filename", "upload.png")
                metadata_source = data

            ext = Path(filename).suffix.lower()
            if not self._is_allowed_ext(ext):
                return json_response({"success": False, "error": f"不支持的文件类型: {ext}"})
            if not file_content:
                return json_response({"success": False, "error": "文件内容为空"})

            metadata = self._parse_upload_metadata(metadata_source)
            image = await self._persist_image(
                file_content=file_content,
                file_ext=ext,
                category=metadata["category"],
                tags=metadata["tags"],
                desc=metadata["desc"],
                scenes=metadata["scenes"],
                overlay_text=metadata.get("overlay_text", ""),
                emotions=metadata.get("emotions") or [],
                character=metadata.get("character", ""),
                scope_mode=metadata["scope_mode"],
                origin_target=metadata["origin_target"],
            )
            if not self._db:
                logger.warning("[PluginAPI] DB 不可用，无法上传图片")
                return json_response({"success": False, "error": "db_service unavailable"}, status_code=503)
            response = {"success": True, "image": image, "hash": image["hash"]}
            # 去重结果供前端提示：完全重复已跳过，视觉相似仍已入库。
            for flag in ("duplicate", "similar"):
                if image.get(flag):
                    response[flag] = True
            return json_response(response)
        except Exception as e:
            logger.error(f"上传图片失败: {e}", exc_info=True)
            return json_response({"success": False, "error": str(e)})

    async def handle_update_image(self):
        try:
            data = await request.json(default={}) or {}
            img_hash = data.get("hash")
            if not img_hash:
                return json_response({"success": False, "error": "缺少 hash"})

            new_cat = data.get("category")
            new_tags = data.get("tags")
            new_desc = data.get("desc")
            new_scenes = data.get("scenes", data.get("scene"))
            new_overlay = data.get("overlay_text")
            new_emotions = data.get("emotions")
            new_character = data.get("character") if "character" in data else None
            new_scope = self._norm_scope(data["scope_mode"]) if "scope_mode" in data else None
            new_favorite = data.get("is_favorite")
            found = self._find_index_entry_by_hash(str(img_hash))
            if not found:
                return json_response({"success": False, "error": "Image not found"})
            target, meta = found

            updates: dict[str, Any] = {}
            if new_tags is not None:
                updates["tags"] = self._split_csv(new_tags)
            if new_desc is not None:
                updates["desc"] = new_desc
            if new_scenes is not None:
                updates["scenes"] = self._split_scenes(new_scenes)
            if new_overlay is not None:
                updates["overlay_text"] = str(new_overlay or "").strip()
            if new_emotions is not None:
                updates["emotions"] = self._split_csv(new_emotions)
            if new_character is not None:
                updates["character"] = self._normalize_character_key(str(new_character or ""))
            if new_scope:
                if new_scope == "local" and not str(meta.get("origin_target", "")).strip():
                    return json_response({"success": False, "error": "Origin target missing"})
                updates["scope_mode"] = new_scope
            if new_favorite is not None:
                updates["is_favorite"] = 1 if new_favorite else 0

            if new_cat and new_cat != meta.get("category"):
                old_path = Path(target)
                if not old_path.exists():
                    return json_response({"success": False, "error": "Source file not found"})
                target_dir = self._cfg.ensure_category_dir(new_cat)
                new_path = self._unique_path(target_dir, old_path.name)
                await self._move_image_file(target, str(new_path), new_cat, updates)
            elif updates:
                async with self._db.file_lock:
                    if "emotions" in updates:
                        allowed = [*self._cfg.categories, str(meta.get("category") or "")]
                        validate_emotion_labels(updates["emotions"], allowed)
                    if not await self._update_index_path(target, updates):
                        return json_response({"success": False, "error": "Update index failed"})
            return json_response({"success": True})
        except Exception as e:
            logger.error(f"更新图片失败: {e}", exc_info=True)
            return json_response({"success": False, "error": str(e)})

    async def handle_delete_image(self):
        try:
            data = await request.json(default={}) or {}
            img_hash = (data.get("hash", "") or "").strip()
            if not img_hash:
                return json_response({"success": False, "error": "缺少 hash"})
            blacklist = data.get("blacklist", False)

            index = self._get_index()
            removed: list[str] = []
            for p, m in index.items():
                if isinstance(m, dict) and m.get("hash") == img_hash:
                    removed.append(p)

            if removed:
                if blacklist and not await self._add_blacklist_hash(img_hash):
                    return json_response({"success": False, "error": "write blacklist failed"})
                deleted_paths: list[str] = []
                for target in removed:
                    try:
                        if await safe_remove_file(target):
                            deleted_paths.append(target)
                    except Exception as e:
                        logger.warning(f"删除文件失败: {e}")
                if not deleted_paths:
                    return json_response({"success": False, "error": "delete file failed"})
                await delete_index_paths(self.plugin, deleted_paths)
                if hasattr(self.plugin, "image_processor_service"):
                    self.plugin.image_processor_service.invalidate_cache(img_hash)
                return json_response({"success": True, "count": len(deleted_paths)})
            return json_response({"success": False, "error": "图片未找到"})
        except Exception as e:
            logger.error(f"删除图片失败: {e}", exc_info=True)
            return json_response({"success": False, "error": str(e)})

    # ── Batch operations ──────────────────────────────────────

    async def handle_batch_delete(self):
        try:
            data = await request.json(default={}) or {}
            hashes = set(data.get("hashes", []))
            if not hashes:
                return json_response({"success": True, "count": 0})
            index = await asyncio.to_thread(self._db.get_entries_by_hashes, list(hashes))
            removed_paths = list(index)
            deleted_paths: list[str] = []
            for p in removed_paths:
                try:
                    if await safe_remove_file(p):
                        deleted_paths.append(p)
                except Exception as e:
                    logger.warning(f"删除文件失败 {p}: {e}")
            if deleted_paths:
                await delete_index_paths(self.plugin, deleted_paths)
            return json_response({"success": True, "count": len(deleted_paths)})
        except Exception as e:
            logger.error(f"批量删除失败: {e}", exc_info=True)
            return json_response({"success": False, "error": str(e)})

    async def handle_batch_move(self):
        try:
            data = await request.json(default={}) or {}
            hashes = set(data.get("hashes", []))
            target_cat = data.get("category")
            if not hashes or not target_cat:
                return json_response({"success": False, "error": "缺少参数"})
            moved_count = 0

            target_dir = self._cfg.ensure_category_dir(target_cat)
            index = await asyncio.to_thread(self._db.get_entries_by_hashes, list(hashes))
            for p, m in list(index.items()):
                if m.get("category") == target_cat:
                    continue
                old = Path(p)
                if not old.exists():
                    continue
                new = self._unique_path(target_dir, old.name)
                await self._move_image_file(p, str(new), target_cat)
                moved_count += 1
            return json_response({"success": True, "count": moved_count})
        except Exception as e:
            logger.error(f"批量移动失败: {e}", exc_info=True)
            return json_response({"success": False, "error": str(e)})

    async def handle_batch_character(self):
        try:
            data = await request.json(default={}) or {}
            hashes = set(data.get("hashes", []))
            character = self._normalize_character_key(str(data.get("character", "") or ""))
            if not hashes:
                return json_response({"success": False, "error": "缺少 hashes"})
            if character and character not in set(self._cfg.get_characters()):
                return json_response({"success": False, "error": f"角色无效: {character}"})
            updated = 0
            index = await asyncio.to_thread(self._db.get_entries_by_hashes, list(hashes))
            for path, meta in index.items():
                if str(meta.get("character", "") or "") == character:
                    continue
                if await self._update_index_path(path, {"character": character}):
                    updated += 1
            return json_response({"success": True, "count": updated})
        except Exception as e:
            logger.error(f"批量分配角色失败: {e}", exc_info=True)
            return json_response({"success": False, "error": str(e)})

    async def handle_batch_scope(self):
        try:
            data = await request.json(default={}) or {}
            hashes = set(data.get("hashes", []))
            scope = self._norm_scope(data.get("scope_mode"))
            if not hashes or not scope:
                return json_response({"success": False, "error": "缺少参数"})
            updated = 0
            skipped = 0

            index = await asyncio.to_thread(self._db.get_entries_by_hashes, list(hashes))
            for p, m in index.items():
                if scope == "local" and not str(m.get("origin_target", "")).strip():
                    skipped += 1
                    continue
                if await self._update_index_path(p, {"scope_mode": scope}):
                    updated += 1
            return json_response({"success": True, "count": updated, "skipped": skipped})
        except Exception as e:
            logger.error(f"批量作用域更新失败: {e}", exc_info=True)
            return json_response({"success": False, "error": str(e)})

    async def handle_batch_favorite(self):
        try:
            data = await request.json(default={}) or {}
            hashes = set(data.get("hashes", []))
            favorite = str(data.get("favorite", "true")).lower() != "false"
            if not hashes:
                return json_response({"success": True, "count": 0})
            updated = 0

            index = await asyncio.to_thread(self._db.get_entries_by_hashes, list(hashes))
            for p, m in index.items():
                if await self._update_index_path(p, {"is_favorite": 1 if favorite else 0}):
                    updated += 1
            return json_response({"success": True, "count": updated})
        except Exception as e:
            logger.error(f"批量收藏失败: {e}", exc_info=True)
            return json_response({"success": False, "error": str(e)})

    async def handle_batch_upload(self):
        try:
            self._prune_batch_upload_tasks()
            files_data = []
            try:
                data = await request.json(default=None)
            except Exception:
                data = None
            if data and "_files" in data:
                for fi in data.get("_files", []):
                    b64 = fi.get("base64", "")
                    content = self._decode_base64_payload(b64)
                    ext = Path(fi.get("name", "upload.png")).suffix.lower()
                    if not self._is_allowed_ext(ext):
                        continue
                    if content:
                        files_data.append(
                            {
                                "filename": fi.get("name", "upload.png"),
                                "content": content,
                                "hash": hashlib.sha256(content).hexdigest(),
                                "ext": ext,
                            }
                        )
                category = str(data.get("category", "")).strip()
                auto_analyze = str(data.get("auto_analyze", "false")).lower() == "true"
                character = self._normalize_character_key(str(data.get("character", "") or ""))
            else:
                files = await request.files()
                form = await request.form()
                category = form.get("category", "").strip()
                auto_analyze = form.get("auto_analyze", "false").lower() == "true"
                character = self._normalize_character_key(str(form.get("character", "") or ""))
                for field_name in files.keys():
                    f = files[field_name]
                    ext = Path(f.filename or "upload.png").suffix.lower()
                    if not self._is_allowed_ext(ext):
                        continue
                    content = await self._read_upload_bytes(f)
                    if content:
                        files_data.append(
                            {
                                "filename": f.filename or "upload.png",
                                "content": content,
                                "hash": hashlib.sha256(content).hexdigest(),
                                "ext": ext,
                            }
                        )

            if not files_data:
                return json_response({"success": False, "error": "没有上传有效的图片文件"})

            fallback = category or (
                self._get_category_keys()[0] if self._get_category_keys() else None
            )
            if not fallback:
                return json_response({"success": False, "error": "未配置任何分类"})

            task_id = str(uuid.uuid4())
            now = self._task_now()
            self.batch_upload_tasks[task_id] = {
                "status": "processing",
                "total": len(files_data),
                "processed": 0,
                "success": 0,
                "failed": 0,
                "results": [],
                "created_at": now,
                "updated_at": now,
            }
            scheduled = self.plugin.task_scheduler.create_task(
                "batch_upload_" + task_id,
                self._process_batch(task_id, files_data, category, auto_analyze, fallback, character),
                retain=False,
            )
            if scheduled is None:
                self.batch_upload_tasks.pop(task_id, None)
                raise RuntimeError("插件已停止，无法创建批量上传任务")
            return json_response({"success": True, "task_id": task_id, "total": len(files_data)})
        except Exception as e:
            logger.error(f"批量上传失败: {e}", exc_info=True)
            return json_response({"success": False, "error": str(e)})

    async def _process_batch(
        self, task_id: str, files_data: list[dict], category: str, auto_analyze: bool, fallback: str, character: str = ""
    ) -> None:
        workers: list[asyncio.Task[Any]] = []
        refreshed_paths: list[str] = []
        try:
            task = self.batch_upload_tasks.get(task_id)
            if not task:
                return
            try:
                concurrency = max(1, min(8, int(getattr(self._cfg, "reanalysis_concurrency", 2) or 2)))
            except (TypeError, ValueError):
                concurrency = 2

            # 当已指定目标分类时：先快速落盘入库，再后台并发补全空语义字段并保留原分类与角色。
            if category:
                persisted: list[tuple[dict, dict]] = []
                for fd in files_data:
                    try:
                        img = await self._persist_image(
                            file_content=fd["content"],
                            file_ext=fd["ext"],
                            category=category,
                            file_hash=fd["hash"],
                            tags=[],
                            desc="",
                            scenes=[],
                            overlay_text="",
                            emotions=[],
                            character=character,
                        )
                        if auto_analyze:
                            persisted.append((fd, img))
                        else:
                            task["results"].append(
                                {"hash": img["hash"], "category": img["category"], "success": True}
                            )
                            task["success"] += 1
                            task["processed"] += 1
                            task["updated_at"] = self._task_now()
                    except asyncio.CancelledError:
                        raise
                    except Exception as e:
                        logger.error(f"处理文件 {fd['filename']} 失败: {e}")
                        task["results"].append(
                            {"filename": fd["filename"], "success": False, "error": str(e)}
                        )
                        task["failed"] += 1
                        task["processed"] += 1
                        task["updated_at"] = self._task_now()

                if auto_analyze and persisted:
                    queue = deque(persisted)
                    proc = getattr(self.plugin, "image_processor_service", None)
                    categories = list(self._cfg.categories or [])

                    async def analyze_worker() -> None:
                        while queue:
                            _fd, img = queue.popleft()
                            try:
                                found = self._find_index_entry_by_hash(img["hash"])
                                if proc and found and categories:
                                    path, current = found
                                    if is_missing_semantics(current):
                                        with model_request_context(concurrency=concurrency, priority=1):
                                            result = await analyze_library_image(proc, path, categories)
                                        fresh = {key: result[key] for key in ANALYSIS_FIELDS}
                                        updates = merge_empty_fields(current, fresh)
                                        allowed = {*categories, str(current.get("category") or "")}
                                        updates["emotions"] = [
                                            emo for emo in updates.get("emotions", []) if emo in allowed
                                        ]
                                        async with self._db.file_lock:
                                            if await self._db.update_path(path, updates):
                                                refreshed_paths.append(path)
                            except asyncio.CancelledError:
                                raise
                            except Exception as e:
                                logger.warning(f"批量入库后自动语义化失败 ({img['hash'][:12]}): {e}")
                            finally:
                                task["results"].append(
                                    {"hash": img["hash"], "category": img["category"], "success": True}
                                )
                                task["success"] += 1
                                task["processed"] += 1
                                task["updated_at"] = self._task_now()

                    workers = [
                        asyncio.create_task(analyze_worker())
                        for _ in range(min(concurrency, len(persisted)))
                    ]
                    await asyncio.gather(*workers)
            else:
                # 未指定分类且勾选自动分析时：并发调用模型识别分类与语义后落盘（仍保留所选角色）。
                queue_files = deque(files_data)

                async def classify_and_save_worker() -> None:
                    while queue_files:
                        fd = queue_files.popleft()
                        tmp: Path | None = None
                        try:
                            tags, desc, scenes = [], "", []
                            overlay_text, emotions = "", []
                            final_cat = fallback
                            if auto_analyze:
                                try:
                                    img_hash = fd["hash"]
                                    tmp = self._data_dir / "temp" / f"{img_hash}_{uuid.uuid4().hex[:8]}{fd['ext']}"
                                    with protect_file(tmp):
                                        tmp.parent.mkdir(parents=True, exist_ok=True)
                                        await asyncio.to_thread(lambda p=tmp, c=fd["content"]: p.write_bytes(c))
                                        proc = getattr(self.plugin, "image_processor_service", None)
                                        if proc:
                                            with model_request_context(concurrency=concurrency, priority=1):
                                                classified = await proc.classify_image(
                                                    event=None,
                                                    file_path=str(tmp),
                                                    categories=list(self._cfg.categories or []),
                                                    content_filtration=False,
                                                )
                                            rc, rt, rd, _, rs, overlay_text, emotions = classified
                                            if rc and rc != getattr(proc, "CATEGORY_FILTERED", None):
                                                final_cat = rc
                                                tags = rt or []
                                                desc = rd or ""
                                                scenes = rs or []
                                                overlay_text = overlay_text or ""
                                                emotions = emotions or []
                                except asyncio.CancelledError:
                                    raise
                                except Exception as e:
                                    logger.warning(f"自动分析失败: {e}")
                                finally:
                                    if tmp is not None:
                                        await safe_remove_file(str(tmp))

                            img = await self._persist_image(
                                file_content=fd["content"],
                                file_ext=fd["ext"],
                                category=final_cat,
                                file_hash=fd["hash"],
                                tags=tags,
                                desc=desc,
                                scenes=scenes,
                                overlay_text=overlay_text,
                                emotions=emotions,
                                character=character,
                            )
                            task["results"].append(
                                {"hash": img["hash"], "category": img["category"], "success": True}
                            )
                            task["success"] += 1
                        except asyncio.CancelledError:
                            raise
                        except Exception as e:
                            logger.error(f"处理文件 {fd['filename']} 失败: {e}")
                            task["results"].append(
                                {"filename": fd["filename"], "success": False, "error": str(e)}
                            )
                            task["failed"] += 1
                        task["processed"] += 1
                        task["updated_at"] = self._task_now()

                workers = [
                    asyncio.create_task(classify_and_save_worker())
                    for _ in range(min(concurrency if auto_analyze else 1, len(files_data)))
                ]
                await asyncio.gather(*workers)

            if refreshed_paths:
                await refresh_search_entries(self.plugin, refreshed_paths)
            if not self._db:
                task["status"] = "failed"
                task["error"] = "db_service unavailable"
                return
            task["status"] = "completed"
            task["completed_at"] = self._task_now()
            task["updated_at"] = task["completed_at"]
        except asyncio.CancelledError:
            for w in workers:
                w.cancel()
            if workers:
                await asyncio.gather(*workers, return_exceptions=True)
            if refreshed_paths:
                await refresh_search_entries(self.plugin, refreshed_paths)
            task = self.batch_upload_tasks.get(task_id)
            if task:
                task.update(status="failed", error="插件卸载，批量上传已停止", completed_at=self._task_now())
            raise
        except Exception as e:
            logger.error(f"批量上传任务 {task_id} 失败: {e}")
            if task_id in self.batch_upload_tasks:
                self.batch_upload_tasks[task_id]["status"] = "failed"
                self.batch_upload_tasks[task_id]["error"] = str(e)
                self.batch_upload_tasks[task_id]["completed_at"] = self._task_now()
                self.batch_upload_tasks[task_id]["updated_at"] = self.batch_upload_tasks[task_id]["completed_at"]

    async def handle_batch_upload_status(self):
        self._prune_batch_upload_tasks()
        task_id = request.query.get("task_id", "").strip()
        if not task_id:
            return json_response({"success": False, "error": "无效的任务ID"})
        task = self.batch_upload_tasks.get(task_id)
        if not task:
            return json_response({"success": False, "error": "任务不存在或已过期"})
        return json_response(
            {
                "success": True,
                "task_id": task_id,
                "status": task["status"],
                "total": task["total"],
                "processed": task["processed"],
                "success_count": task["success"],
                "failed_count": task["failed"],
                "error": task.get("error", ""),
                "results": task.get("results", []),
            }
        )
