"""Pieces every stand-in service shares: scope-token verification, a small durable store, API keys, error bodies."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path

from fastapi import Header, HTTPException, Request
from pydantic import BaseModel
from fastapi.responses import JSONResponse

import energymind_contracts as c


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


class ScopeVerifier:
    """Verifies the agent's scope tokens ("scope.<payload>.<hmac>") with the shared secret: a service never trusts a
    caller's claim about which assets it may read (contract: refuse an asset outside scope_token)."""

    def __init__(self, secret: bytes):
        self._secret = secret

    def covers(self, token: str, asset_id: str | None) -> bool:
        try:
            head, payload, sig = token.split(".")
            good = hmac.new(self._secret, payload.encode(), hashlib.sha256).hexdigest()
            if head != "scope" or not hmac.compare_digest(sig, good):
                return False
            body = json.loads(_unb64(payload))
        except (ValueError, TypeError, json.JSONDecodeError):
            return False
        if time.time() > body["x"]:
            return False
        return asset_id is None or asset_id in body["n"]


def scope_from_env() -> ScopeVerifier:
    secret = os.environ.get("EMS_SCOPE_SECRET") or os.environ.get("EM_HMAC_SECRET")
    if not secret:
        raise RuntimeError("EMS_SCOPE_SECRET is not set: the service refuses to start without it (fail closed)")
    return ScopeVerifier(secret.encode())


class KV:
    """A tiny durable key-value store (SQLite, one table per name). Writes are short IMMEDIATE transactions."""

    def __init__(self, path: str | Path):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._db() as db:
            db.execute("PRAGMA journal_mode=WAL")

    def _db(self):
        return sqlite3.connect(self.path, timeout=30, isolation_level=None)

    def _ensure(self, db, table: str) -> None:
        db.execute(f'CREATE TABLE IF NOT EXISTS "{table}" (k TEXT PRIMARY KEY, v TEXT NOT NULL, ts REAL NOT NULL)')

    def get(self, table: str, key: str):
        db = self._db()
        try:
            self._ensure(db, table)
            row = db.execute(f'SELECT v FROM "{table}" WHERE k=?', (key,)).fetchone()
            return json.loads(row[0]) if row else None
        finally:
            db.close()

    def put(self, table: str, key: str, value, *, overwrite: bool = True) -> bool:
        db = self._db()
        try:
            with self._lock:
                db.execute("BEGIN IMMEDIATE")
                self._ensure(db, table)
                verb = "INSERT OR REPLACE" if overwrite else "INSERT OR IGNORE"
                cur = db.execute(f'{verb} INTO "{table}" VALUES (?,?,?)', (key, json.dumps(value, default=str), time.time()))
                db.execute("COMMIT")
                return cur.rowcount == 1
        finally:
            db.close()

    def delete(self, table: str, key: str) -> None:
        db = self._db()
        try:
            with self._lock:
                self._ensure(db, table)
                db.execute(f'DELETE FROM "{table}" WHERE k = ?', (key,))
                db.commit()
        finally:
            db.close()

    def all(self, table: str) -> list:
        db = self._db()
        try:
            self._ensure(db, table)
            return [json.loads(r[0]) for r in db.execute(f'SELECT v FROM "{table}" ORDER BY ts').fetchall()]
        finally:
            db.close()

    def once(self, table: str, key: str, fn: Callable[[], dict]) -> dict:
        """Idempotency: the first result for a key is stored and returned for every retry."""
        got = self.get(table, key)
        if got is not None:
            return got
        value = fn()
        self.put(table, key, value, overwrite=False)
        return self.get(table, key)


def error(code: str, message: str, request: Request | None = None) -> JSONResponse:
    rid = (request.headers.get("x-request-id") if request else None) or uuid.uuid4().hex[:16]
    body = c.ErrorBody(request_id=rid, error=c.ErrorDetail(code=code, message=message[:500],
                                                          retryable=code == "DEPENDENCY_UNAVAILABLE"))
    return JSONResponse(status_code=c.HTTP_STATUS[code], content=body.model_dump(mode="json"))


def key_guard(env_name: str):
    """A FastAPI dependency: the X-API-Key header must equal the key in `env_name` (constant time)."""
    def dep(x_api_key: str | None = Header(default=None)) -> None:
        expected = os.environ.get(env_name)
        if not expected:
            raise HTTPException(503, f"{env_name} not configured")
        if not x_api_key or not hmac.compare_digest(x_api_key.encode(), expected.encode()):
            raise HTTPException(401, "invalid API key")
    return dep

class ChaosIn(BaseModel):
    down: bool


def install_chaos(app, admin_env: str = "EMS_ADMIN_KEY") -> None:
    """Admin switch for the test bench's chaos toggles: while `down`, every /v1 call except /v1/admin answers 503
    with an ErrorBody, exactly as an outage of the real service would look to the agent."""
    from fastapi import Depends

    app.state.chaos_down = False

    @app.middleware("http")
    async def _chaos(request: Request, call_next):
        if app.state.chaos_down and request.url.path.startswith("/v1/") and not request.url.path.startswith("/v1/admin"):
            return error("DEPENDENCY_UNAVAILABLE", "service down (chaos switch)", request)
        return await call_next(request)

    @app.post("/v1/admin/chaos", dependencies=[Depends(key_guard(admin_env))])
    def chaos(body: ChaosIn):
        app.state.chaos_down = body.down
        return {"down": body.down}
