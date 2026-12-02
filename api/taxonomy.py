"""TaxonomyRoutes methods for PluginAPI."""

import asyncio
from pathlib import Path

from astrbot.api import logger
from astrbot.api.web import json_response, request

from ..core.db.index_manager import delete_index_paths, invalidate_search, refresh_search_entries
from ..core.util.normalization import (
    normalize_category_key,
)
from ..core.util.safe_io import safe_remove_file, storage_write

class TaxonomyRoutes:
    # ── Categories ────────────────────────────────────────────

    async def handle_categories(self):
        if request.method == "POST":
            return await self._categories_update()
        return await self._categories_list()

    async def _categories_list(self):
        try:
            cats = {key: 0 for key in self._get_category_keys()}
            for meta in self._get_index().values():
                if isinstance(meta, dict):
                    c = str(meta.get("category", "unknown"))
                    cats[c] = cats.get(c, 0) + 1
            return json_response({"success": True, "categories": cats})
        except Exception as e:
            logger.error(f"获取分类失败: {e}")
            return json_response({"success": False, "error": str(e)})

    async def _categories_update(self):
        try:
            data = await request.json(default={}) or {}
            items = data.get("categories", [])
            if not isinstance(items, list) or not items:
                return json_response({"success": False, "error": "分类列表无效"})

            keys: list[str] = []
            info: dict[str, dict] = {}
            seen: set[str] = set()
            seen_names: dict[str, str] = {}
            for item in items:
                if isinstance(item, dict) and item.get("key"):
                    try:
                        key = normalize_category_key(item["key"])
                    except ValueError as exc:
                        return json_response({"success": False, "error": str(exc)}, status_code=400)
                    if key in seen:
                        return json_response({"success": False, "error": f"分类 key 重复: {key}"}, status_code=400)
                    seen.add(key)
                    keys.append(key)
                    name = str(item.get("name", "")).strip()[:40]
                    desc = str(item.get("desc", "")).strip()[:200]
                    name_key = name.casefold()
                    if name_key and name_key in seen_names:
                        return json_response(
                            {
                                "success": False,
                                "error": f"分类显示名称重复: {name}（{seen_names[name_key]} / {key}）",
                            },
                            status_code=400,
                        )
                    if name_key:
                        seen_names[name_key] = key
                    if name or desc:
                        info[key] = {"name": name, "desc": desc}
                elif isinstance(item, str):
                    try:
                        key = normalize_category_key(item)
                    except ValueError as exc:
                        return json_response({"success": False, "error": str(exc)}, status_code=400)
                    if key in seen:
                        return json_response({"success": False, "error": f"分类 key 重复: {key}"}, status_code=400)
                    seen.add(key)
                    keys.append(key)

            if not keys:
                return json_response({"success": False, "error": "分类列表无效"})

            cur_info = dict(self._cfg.category_info or {})
            updated_info = {key: cur_info.get(key, {}) for key in keys}
            updated_info.update(info)
            if not self.plugin.update_config({"categories": keys, "category_info": updated_info}):
                raise OSError("分类配置保存失败")
            self._cfg.ensure_category_dirs(keys)
            return json_response({"success": True, "categories": keys})
        except Exception as e:
            logger.error(f"更新分类失败: {e}", exc_info=True)
            return json_response({"success": False, "error": str(e)})

    @storage_write
    async def handle_delete_category(self):
        try:
            data = await request.json(default={}) or {}
            try:
                key = normalize_category_key(data.get("key", ""))
            except ValueError as exc:
                return json_response({"success": False, "error": str(exc)}, status_code=400)

            cur_cats = list(self._cfg.categories or [])
            if key not in cur_cats:
                return json_response({"success": False, "error": "分类不存在"})
            if len(cur_cats) <= 1:
                return json_response({"success": False, "error": "至少需要保留1个分类"})

            updated = [c for c in cur_cats if c != key]
            deleted = 0

            index = self._get_index()
            deleted_paths: list[str] = []
            for p, m in list(index.items()):
                if not isinstance(m, dict) or m.get("category") != key:
                    continue
                old = Path(p)
                try:
                    if not old.exists() or await safe_remove_file(str(old)):
                        deleted_paths.append(p)
                        deleted += 1
                        h = m.get("hash")
                        if h and hasattr(self.plugin, "image_processor_service"):
                            self.plugin.image_processor_service.invalidate_cache(h)
                except Exception as ex:
                    logger.warning(f"删除分类文件失败: {old}, {ex}")

            if deleted_paths:
                await delete_index_paths(self.plugin, deleted_paths)

            cat_dir = self._data_dir / "categories" / key
            try:
                if cat_dir.exists():
                    await asyncio.to_thread(cat_dir.rmdir)
            except Exception as e:
                logger.warning(f"删除分类目录失败: {cat_dir}, {e}")

            if self._db.get_category_counts().get(key, 0):
                raise RuntimeError("分类中仍有未能删除的图片，已保留分类")
            previous_info = dict(self._cfg.category_info or {})
            info = dict(previous_info)
            info.pop(key, None)
            if not self.plugin.update_config({"categories": updated, "category_info": info}):
                raise OSError("分类配置保存失败")
            try:
                affected = await self._db.remove_emotion_label(key)
            except Exception:
                if not self.plugin.update_config({"categories": cur_cats, "category_info": previous_info}):
                    logger.error("删除分类失败后无法恢复分类配置")
                raise
            await refresh_search_entries(self.plugin, affected)

            return json_response(
                {"success": True, "deleted": key, "categories": updated, "deleted_files": deleted}
            )
        except Exception as e:
            logger.error(f"删除分类失败: {e}", exc_info=True)
            return json_response({"success": False, "error": str(e)})

    async def handle_characters(self):
        if request.method == "POST":
            return await self._characters_update()
        return await self._characters_list()

    async def _characters_list(self):
        try:
            counts = self._db.get_character_counts() if self._db and hasattr(self._db, "get_character_counts") else {}
            return json_response(
                {
                    "success": True,
                    "characters": self._build_characters_list(counts),
                    "unassigned": int(counts.get("", 0) or 0),
                }
            )
        except Exception as e:
            logger.error(f"获取角色列表失败: {e}")
            return json_response({"success": False, "error": str(e)})

    async def _characters_update(self):
        try:
            data = await request.json(default={}) or {}
            items = data.get("characters", [])
            if not isinstance(items, list):
                return json_response({"success": False, "error": "角色列表无效"})
            keys: list[str] = []
            info: dict[str, dict] = {}
            seen: set[str] = set()
            for item in items:
                if isinstance(item, dict) and item.get("key"):
                    key = self._normalize_character_key(str(item.get("key") or ""))
                    if not key or key in seen:
                        continue
                    seen.add(key)
                    keys.append(key)
                    name = str(item.get("name", "") or "").strip()
                    desc = str(item.get("desc", "") or "").strip()
                    info[key] = {"name": name or key, "desc": desc}
                elif isinstance(item, str):
                    key = self._normalize_character_key(item)
                    if not key or key in seen:
                        continue
                    seen.add(key)
                    keys.append(key)
            if not self._cfg.update_config({"characters": keys, "character_info": info}):
                raise OSError("角色配置保存失败")
            counts = self._db.get_character_counts() if self._db and hasattr(self._db, "get_character_counts") else {}
            return json_response(
                {
                    "success": True,
                    "characters": self._build_characters_list(counts),
                }
            )
        except Exception as e:
            logger.error(f"更新角色列表失败: {e}", exc_info=True)
            return json_response({"success": False, "error": str(e)})

    async def handle_character_personas(self):
        """读取人格名称并维护人格到角色的关联。"""
        try:
            manager = getattr(getattr(self.plugin, "context", None), "persona_manager", None)
            personas = getattr(manager, "personas_v3", None)
            if not isinstance(personas, list):
                return json_response({"success": False, "error": "无法获取人格列表"}, status_code=503)
            ids = sorted({str(item.get("name") or "").strip() for item in personas
                          if isinstance(item, dict) and str(item.get("name") or "").strip()})
            mapping = dict(getattr(self._cfg, "persona_character_map", {}) or {})
            if request.method == "POST":
                data = await request.json(default={}) or {}
                if "isolation" in data:
                    if not isinstance(data["isolation"], bool):
                        return json_response({"success": False, "error": "开关状态无效"}, status_code=400)
                    if not self._cfg.update_config({"persona_character_isolation": data["isolation"]}):
                        raise OSError("人格隔离设置保存失败")
                    return json_response({"success": True, "personas": ids, "mapping": mapping,
                                          "isolation": self._cfg.persona_character_isolation})
                persona_id = str(data.get("persona_id") or "").strip()
                character = self._normalize_character_key(str(data.get("character") or ""))
                if persona_id not in ids and persona_id not in mapping:
                    return json_response({"success": False, "error": "人格不存在"}, status_code=400)
                known = set(self._cfg.get_characters()) | set(self._db.get_character_counts())
                if character and character not in known:
                    return json_response({"success": False, "error": "角色不存在"}, status_code=400)
                mapping[persona_id] = character
                if not self._cfg.update_config({"persona_character_map": mapping}):
                    raise OSError("人格关联保存失败")
            return json_response({"success": True, "personas": ids, "mapping": mapping,
                                  "isolation": getattr(self._cfg, "persona_character_isolation", False)})
        except Exception as e:
            logger.error(f"人格关联操作失败: {e}", exc_info=True)
            return json_response({"success": False, "error": str(e)}, status_code=500)

    async def handle_delete_character(self):
        try:
            data = await request.json(default={}) or {}
            key = self._normalize_character_key(str(data.get("key") or ""))
            if not key:
                return json_response({"success": False, "error": "缺少 key"})
            updated = [item for item in self._cfg.get_characters() if item != key]
            info = dict(self._cfg.character_info or {})
            info.pop(key, None)
            if not self._cfg.update_config({"characters": updated, "character_info": info}):
                raise OSError("角色配置保存失败")
            self._db.clear_character(key)
            invalidate_search(self.plugin)
            return json_response({"success": True, "deleted": key, "characters": updated})
        except Exception as e:
            logger.error(f"删除角色失败: {e}", exc_info=True)
            return json_response({"success": False, "error": str(e)})

    async def handle_get_emotions(self):
        try:
            info = self._cfg.get_category_info()
            return json_response({"success": True, "emotions": info})
        except Exception as e:
            logger.error(f"获取情绪分类失败: {e}")
            return json_response({"success": False, "error": str(e)})
