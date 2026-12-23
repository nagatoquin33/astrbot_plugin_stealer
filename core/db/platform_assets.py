"""平台资源只随对应图片迁移，不参与语义索引。"""
import time


class PlatformAssets:
    ASSET_FIELDS = ("qq_emoji_id", "qq_emoji_package_id", "qq_key", "custom_face_id",
                    "custom_face_md5", "custom_face_owner", "qqbot_media_ref",
                    "qqbot_media_updated_at", "feedback_score")

    def _ensure_platform_schema(self, conn):
        conn.execute("""CREATE TABLE IF NOT EXISTS emoji_platform_asset (
            path TEXT PRIMARY KEY REFERENCES emoji(path) ON DELETE CASCADE ON UPDATE CASCADE,
            qq_emoji_id TEXT, qq_emoji_package_id TEXT, qq_key TEXT,
            custom_face_id TEXT, custom_face_md5 TEXT, custom_face_owner TEXT,
            qqbot_media_ref TEXT, qqbot_media_updated_at INTEGER,
            feedback_score REAL DEFAULT 0)""")
        conn.execute("""CREATE TABLE IF NOT EXISTS platform_media_cache (
            platform_key TEXT, content_hash TEXT, media_payload TEXT NOT NULL,
            expires_at INTEGER NOT NULL, PRIMARY KEY (platform_key, content_hash))""")
        columns = {r[1] for r in conn.execute("PRAGMA table_info(emoji_pending)")}
        if "platform_json" not in columns:
            conn.execute("ALTER TABLE emoji_pending ADD COLUMN platform_json TEXT")

    def _asset_fields(self, meta):
        return {k: meta[k] for k in self.ASSET_FIELDS if meta.get(k) is not None}

    def _save_asset(self, conn, path, meta):
        values = self._asset_fields(meta)
        if values:
            updates = ", ".join(f"{field}=excluded.{field}" for field in values)
            conn.execute(f"INSERT INTO emoji_platform_asset(path,{','.join(values)}) "
                         f"VALUES (?,{','.join('?' for _ in values)}) "
                         f"ON CONFLICT(path) DO UPDATE SET {updates}", (path, *values.values()))

    def get_platform_asset(self, path):
        with self._get_connection() as conn:
            row = conn.execute("SELECT * FROM emoji_platform_asset WHERE path=?",
                               (self._store_path(path),)).fetchone()
            return dict(row) if row else {}

    def cached_media(self, key, digest):
        with self._get_connection() as conn:
            row = conn.execute("SELECT media_payload FROM platform_media_cache "
                               "WHERE platform_key=? AND content_hash=? AND expires_at>?",
                               (key, digest, int(time.time()) + 60)).fetchone()
            return row[0] if row else None

    def cache_media(self, key, digest, payload, ttl):
        with self._get_connection() as conn:
            now = int(time.time())
            conn.execute("DELETE FROM platform_media_cache WHERE expires_at<=? OR "
                         "(platform_key=? AND content_hash=?)", (now + 60, key, digest))
            if payload and ttl > 60:
                conn.execute("INSERT OR REPLACE INTO platform_media_cache VALUES (?,?,?,?)",
                             (key, digest, payload, now + ttl))

    def add_feedback(self, path, delta):
        with self._get_connection() as conn:
            conn.execute("""INSERT INTO emoji_platform_asset(path, feedback_score)
                SELECT path, ? FROM emoji WHERE path=?
                ON CONFLICT(path) DO UPDATE SET feedback_score=
                max(-5, min(5, feedback_score + excluded.feedback_score))""",
                         (delta, self._store_path(path)))

    def feedback_scores(self, paths):
        scores = {}
        if not paths:
            return scores
        size = self._RELATED_FETCH_CHUNK_SIZE
        with self._get_connection() as conn:
            for start in range(0, len(paths), size):
                values = [self._store_path(p) for p in paths[start:start + size]]
                rows = conn.execute(
                    f"SELECT path, feedback_score FROM emoji_platform_asset WHERE path IN ({','.join('?' for _ in values)})",
                    values,
                )
                scores.update((self._resolve_path(row[0]), row[1]) for row in rows)
        return scores
