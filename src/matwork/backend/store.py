"""Product metadata and admission ledger. AiiDA owns all real calculations."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path


def json_text(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


class Store:
    def __init__(self, data_dir):
        self.root = Path(data_dir).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "catalog.sqlite3"
        with self.connect() as db:
            if db.execute("PRAGMA user_version").fetchone()[0] > 1:
                raise RuntimeError("用户数据来自更新版本的软件；请升级程序，不能降级打开此目录")
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS projects(id TEXT PRIMARY KEY,name TEXT NOT NULL,created_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS structures(id TEXT PRIMARY KEY,project_id TEXT NOT NULL REFERENCES projects(id),payload TEXT NOT NULL,created_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY,project_id TEXT NOT NULL REFERENCES projects(id),structure_id TEXT NOT NULL REFERENCES structures(id),submission_id TEXT UNIQUE NOT NULL,payload_hash TEXT NOT NULL,request TEXT NOT NULL,bundle TEXT NOT NULL,state TEXT NOT NULL,workflow_uuid TEXT,message TEXT NOT NULL DEFAULT '',result TEXT,extra TEXT NOT NULL DEFAULT '{}',created_at TEXT NOT NULL,updated_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY AUTOINCREMENT,run_id TEXT NOT NULL REFERENCES runs(id),timestamp TEXT NOT NULL,type TEXT NOT NULL,message TEXT NOT NULL,payload TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS assets(id TEXT PRIMARY KEY,kind TEXT NOT NULL,name TEXT NOT NULL,filename TEXT NOT NULL,sha256 TEXT NOT NULL,path TEXT NOT NULL,size_bytes INTEGER NOT NULL,license_text TEXT NOT NULL,created_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS imports(id TEXT PRIMARY KEY,project_id TEXT NOT NULL REFERENCES projects(id),structure_id TEXT NOT NULL REFERENCES structures(id),payload TEXT NOT NULL,created_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY,value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS service_control(key TEXT PRIMARY KEY,value TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS runs_project ON runs(project_id,created_at);
                CREATE INDEX IF NOT EXISTS events_run ON events(run_id,id);
            """)
            # Additive migrations preserve existing user catalogs.
            columns = {row[1] for row in db.execute("PRAGMA table_info(assets)")}
            if "metadata" not in columns:
                db.execute("ALTER TABLE assets ADD COLUMN metadata TEXT NOT NULL DEFAULT '{}' ")
            db.execute("PRAGMA user_version=1")

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=20)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def rows(self, sql, params=()):
        with self.connect() as db:
            return [dict(row) for row in db.execute(sql, params).fetchall()]

    def one(self, sql, params=()):
        rows = self.rows(sql, params)
        return rows[0] if rows else None

    def execute(self, sql, params=()):
        with self.connect() as db:
            return db.execute(sql, params).lastrowid
