"""SQLite library queries operations."""

from typing import Any




class LibraryQueries:
    # ── 分页查询 ──

    # 排序字段白名单（防止SQL注入）
    _VALID_ORDER_FIELDS = {
        "newest": "e.created_at DESC, e.path DESC",
        "oldest": "e.created_at ASC, e.path ASC",
        "least_used": "e.use_count ASC, e.created_at ASC, e.path ASC",
        "most_used": "e.use_count DESC, e.last_used_at DESC, e.path ASC",
        "last_used": "e.last_used_at DESC, e.use_count DESC, e.path ASC",
    }

    _LIBRARY_CLAUSES = {
        "qq": "e.source = 'qq_fav'",
        "general": "COALESCE(e.source, '') != 'qq_fav' AND COALESCE(e.is_favorite, 0) = 0 AND TRIM(COALESCE(e.character, '')) = ''",
        "favorites": "COALESCE(e.source, '') != 'qq_fav' AND e.is_favorite = 1",
        "characters": "COALESCE(e.source, '') != 'qq_fav' AND COALESCE(e.is_favorite, 0) = 0 AND TRIM(COALESCE(e.character, '')) != ''",
    }

    def get_library_counts(self) -> dict[str, int]:
        clauses = dict(self._LIBRARY_CLAUSES)
        clauses["automatic"] = clauses["general"] + " AND TRIM(COALESCE(e.retention_class, 'native')) NOT IN ('external', 'pinned')"
        with self._get_connection() as conn:
            aggregates = ", ".join(f"SUM(CASE WHEN {clause} THEN 1 ELSE 0 END) AS {key}" for key, clause in clauses.items())
            row = conn.execute(f"SELECT {aggregates} FROM emoji e").fetchone()
            return {key: int(row[key] or 0) for key in clauses}

    def list_paths_missing_phash(self, limit: int = 500) -> list[str]:
        """列出正式库中缺少感知哈希的图片路径，供启动回填。"""
        with self._get_connection() as conn:
            rows = conn.execute(
                "SELECT path FROM emoji WHERE (phash IS NULL OR phash = '') "
                "ORDER BY created_at ASC, path ASC LIMIT ?",
                (max(0, int(limit)),),
            ).fetchall()
            return [self._resolve_path(r["path"]) for r in rows]

    def list_hashes_missing_semantics(
        self,
        limit: int = 500,
        *,
        library: str = "",
        category: str | None = None,
        character: str | None = None,
        favorite_only: bool = False,
        include_secondary: bool = True,
    ) -> tuple[list[str], int]:
        """筛选缺少完整语义元数据的正式库图片 hash，支持按子库、分类、角色过滤。"""
        missing_clause = (
            "TRIM(COALESCE(e.desc, '')) = '' "
            "OR (NOT EXISTS (SELECT 1 FROM emoji_tag t WHERE t.path = e.path) "
            "    AND NOT EXISTS (SELECT 1 FROM emoji_scene s WHERE s.path = e.path))"
        )
        where_clauses: list[str] = ["e.hash != ''", f"({missing_clause})"]
        params: list[Any] = []

        library_clause = self._LIBRARY_CLAUSES.get(library)
        if library_clause:
            where_clauses.append(library_clause)

        if category:
            if include_secondary:
                where_clauses.append(
                    "(e.category = ? OR EXISTS ("
                    "SELECT 1 FROM json_each("
                    "CASE WHEN json_valid(e.emotions_json) THEN e.emotions_json ELSE '[]' END"
                    ") j WHERE j.value = ?))"
                )
                params.extend([category, category])
            else:
                where_clauses.append("e.category = ?")
                params.append(category)

        if character == "__none__":
            where_clauses.append("(e.character IS NULL OR e.character = '')")
        elif character:
            where_clauses.append("e.character = ?")
            params.append(character)

        if favorite_only:
            where_clauses.append("e.is_favorite = 1")

        where_sql = " AND ".join(where_clauses)
        with self._get_connection() as conn:
            total_row = conn.execute(
                f"SELECT COUNT(DISTINCT e.hash) AS cnt FROM emoji e WHERE {where_sql}",
                params,
            ).fetchone()
            total_missing = int(total_row["cnt"] or 0) if total_row else 0
            if total_missing == 0 or limit <= 0:
                return [], total_missing
            rows = conn.execute(
                f"SELECT e.hash FROM emoji e WHERE {where_sql} "
                "GROUP BY e.hash ORDER BY MAX(e.created_at) DESC, MIN(e.path) ASC LIMIT ?",
                [*params, max(0, int(limit))],
            ).fetchall()
            return [r["hash"] for r in rows], total_missing

    def get_category_counts(self) -> dict[str, int]:
        with self._get_connection() as conn:
            return {row["category"]: row["cnt"] for row in conn.execute(
                "SELECT category, COUNT(*) AS cnt FROM emoji GROUP BY category"
            )}

    def get_emojis_paginated(
        self,
        page: int = 1,
        page_size: int = 50,
        category: str | None = None,
        sort_order: str = "newest",
        search_query: str | None = None,
        scope_target: str | None = None,
        favorite_only: bool = False,
        character: str | None = None,
        library: str = "",
        include_secondary: bool = False,
    ) -> tuple[list[dict[str, Any]], int, dict[str, int]]:
        """分页获取表情包列表，支持过滤、搜索和排序。

        Args:
            page: 页码（从1开始）
            page_size: 每页数量
            category: 分类过滤（可选）
            sort_order: 排序方式 - "newest"(最新), "oldest"(最旧), "most_used"(最常用)
            search_query: 搜索关键词（匹配标签、描述、场景）
            scope_target: scope 过滤目标（可选）
            favorite_only: 仅显示收藏的表情包

        Returns:
            tuple: (图片列表, 总数, 分类统计)
        """
        # 白名单验证排序字段（防止SQL注入）
        order_sql = self._VALID_ORDER_FIELDS.get(sort_order, "e.created_at DESC")

        with self._get_connection() as conn:
            # 构建基础查询条件
            where_clauses: list[str] = []
            params: list[Any] = []
            category_count_where_clauses: list[str] = []
            category_count_params: list[Any] = []

            library_clause = self._LIBRARY_CLAUSES.get(library)
            if library_clause:
                where_clauses.append(library_clause)
                category_count_where_clauses.append(library_clause)

            # 分类过滤
            if category:
                if include_secondary:
                    where_clauses.append("(e.category = ? OR EXISTS (SELECT 1 FROM json_each(CASE WHEN json_valid(e.emotions_json) THEN e.emotions_json ELSE '[]' END) j WHERE j.value = ?))")
                    params.extend([category, category])
                else:
                    where_clauses.append("e.category = ?")
                    params.append(category)

            if character == "__none__":
                where_clauses.append("(e.character IS NULL OR e.character = '')")
            elif character:
                where_clauses.append("e.character = ?")
                params.append(character)

            # 收藏过滤
            if favorite_only:
                where_clauses.append("e.is_favorite = 1")
                category_count_where_clauses.append("e.is_favorite = 1")

            # scope 过滤
            if scope_target:
                where_clauses.append("(e.scope_mode = 'public' OR e.origin_target = ?)")
                params.append(scope_target)
                category_count_where_clauses.append(
                    "(e.scope_mode = 'public' OR e.origin_target = ?)"
                )
                category_count_params.append(scope_target)

            # 搜索过滤（描述/标签/场景/分类/hash/来源/文件名/路径）
            if search_query:
                search_clause = (
                    "(e.desc LIKE ? OR e.category LIKE ? OR e.hash LIKE ?"
                    " OR e.origin_target LIKE ? OR e.source LIKE ? OR e.path LIKE ?"
                    " OR e.overlay_text LIKE ? OR e.character LIKE ?"
                    " OR EXISTS("
                    "SELECT 1 FROM emoji_tag t WHERE t.path = e.path AND t.tag LIKE ?"
                    ") OR EXISTS("
                    "SELECT 1 FROM emoji_scene s WHERE s.path = e.path AND s.scene LIKE ?"
                    "))"
                )
                search_clause = search_clause.replace("LIKE ?", r"LIKE ? ESCAPE '\'")
                for term in dict.fromkeys(search_query.split(maxsplit=7)):
                    literal = term.replace("\\", "\\\\").replace("%", r"\%").replace("_", r"\_")
                    search_pattern = f"%{literal}%"
                    where_clauses.append(search_clause)
                    params.extend([search_pattern] * 10)
                    category_count_where_clauses.append(search_clause)
                    category_count_params.extend([search_pattern] * 10)

            where_sql = ""
            if where_clauses:
                where_sql = "WHERE " + " AND ".join(where_clauses)

            category_count_where_sql = ""
            if category_count_where_clauses:
                category_count_where_sql = "WHERE " + " AND ".join(category_count_where_clauses)

            # 计算总数
            count_sql = f"SELECT COUNT(*) as cnt FROM emoji e {where_sql}"
            total = conn.execute(count_sql, params).fetchone()["cnt"]

            # 分类统计（用于侧边栏显示）
            cat_count_sql = f"""
                SELECT e.category, COUNT(*) as cnt
                FROM emoji e {category_count_where_sql}
                GROUP BY e.category
            """
            if include_secondary:
                cat_count_sql = f"""
                    SELECT category, COUNT(*) AS cnt FROM (
                        SELECT e.path, e.category AS category FROM emoji e {category_count_where_sql}
                        UNION
                        SELECT e.path, j.value AS category FROM emoji e,
                            json_each(CASE WHEN json_valid(e.emotions_json) THEN e.emotions_json ELSE '[]' END) j
                        {category_count_where_sql}
                    ) WHERE category IS NOT NULL AND category != '' GROUP BY category
                """
                category_count_params = category_count_params * 2
            cat_rows = conn.execute(cat_count_sql, category_count_params).fetchall()
            category_counts = {r["category"]: r["cnt"] for r in cat_rows}

            # 分页查询
            offset = (page - 1) * page_size
            limit = page_size

            data_sql = f"""
                SELECT e.path, e.hash, e.category, e.desc, e.scope_mode,
                       e.origin_target, e.created_at, e.use_count, e.last_used_at,
                       e.is_favorite, e.reviewed_at, e.source,
                       e.source_url, e.original_name, e.width, e.height,
                       e.format, e.bytes, e.add_method,
                       e.overlay_text, e.emotions_json, e.character, e.retention_class
                FROM emoji e {where_sql}
                ORDER BY {order_sql}
                LIMIT ? OFFSET ?
            """
            rows = conn.execute(data_sql, params + [limit, offset]).fetchall()

            if not rows:
                return [], total, category_counts

            # 批量获取标签和场景（解决N+1问题）
            paths = [r["path"] for r in rows]
            tags_map = self._load_related_map(
                conn, table="emoji_tag", value_column="tag", paths=paths
            )
            scenes_map = self._load_related_map(
                conn, table="emoji_scene", value_column="scene", paths=paths
            )

            # 构建结果列表
            images: list[dict[str, Any]] = []
            for row in rows:
                item = dict(row)
                item["tags"] = tags_map.get(row["path"], [])
                item["scenes"] = scenes_map.get(row["path"], [])
                images.append(self._hydrate_entry(item))

            return images, total, category_counts
