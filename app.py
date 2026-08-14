"""
AutoInsight FastAPI backend.

Exposes:
  - Session-scoped dataset upload + multi-prompt analysis with SSE progress streaming
  - A minimal HTML chat-style frontend at "/"
  - A password-protected admin panel at "/admin" for runtime configuration
    (provider/model, rate limits, session limits) and past-session log viewing

Run locally:
  uvicorn app:app --host 0.0.0.0 --port 7860

Environment variables:
  GROQ_API_KEY / GEMINI_API_KEY / OLLAMA_API_KEY   -> LLM provider credentials
  ADMIN_USERNAME (default "admin")
  ADMIN_PASSWORD (default "changeme" -- SET THIS IN PRODUCTION / HF SPACE SECRETS)
"""

from __future__ import annotations

import asyncio
import json
import os
import queue
import secrets
import shutil
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional


def load_env_file() -> None:
    env_path = Path(".env")
    if not env_path.exists():
        return

    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()

        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)

        os.environ.setdefault(
            key.strip(),
            value.strip().strip('"').strip("'")
        )


# Load .env BEFORE importing modules that may read environment variables.
load_env_file()


from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    RedirectResponse,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles
from starlette.middleware.sessions import SessionMiddleware

from config.model_config import default_model_for_provider
from config.settings import BASE_DIR, MAX_DATASET_BYTES, MAX_DATASET_MB, SUPPORTED_EXTENSIONS
from graph.workflow import run_workflow
from utils.logger import RunLogger

# --------------------------------------------------------------------------
# Runtime configuration (admin-editable, in-memory; not persisted across restarts
# by design -- keep it simple. Swap for a small JSON file or DB if you need
# persistence across HF Space restarts.)
# --------------------------------------------------------------------------



@dataclass
class RuntimeConfig:
    provider: str = os.getenv("DEFAULT_PROVIDER", "groq")
    model: str = ""  # blank -> provider default
    max_sessions: int = 5
    session_ttl_minutes: int = 30
    rate_limit_per_minute: int = 10  # analyze requests per session per minute
    max_upload_mb: int = MAX_DATASET_MB

    def effective_model(self) -> str:
        return self.model or default_model_for_provider(self.provider)


CONFIG = RuntimeConfig()
CONFIG_LOCK = threading.Lock()

WEB_DATA_DIR = BASE_DIR / "outputs" / "web_sessions"
WEB_DATA_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------
# Session management
# --------------------------------------------------------------------------


@dataclass
class Session:
    session_id: str
    created_at: float
    last_active: float
    dataset_path: Optional[Path] = None
    dataset_name: Optional[str] = None
    dataset_columns: list[str] = field(default_factory=list)
    history: list[dict[str, Any]] = field(default_factory=list)
    request_timestamps: list[float] = field(default_factory=list)
    busy: bool = False

    @property
    def dir(self) -> Path:
        return WEB_DATA_DIR / self.session_id

    @property
    def chart_dir(self) -> Path:
        return self.dir / "charts"

    @property
    def report_dir(self) -> Path:
        return self.dir / "reports"

    @property
    def log_dir(self) -> Path:
        return self.dir / "logs"

    def touch(self) -> None:
        self.last_active = time.time()

    def expires_at(self) -> float:
        return self.last_active + CONFIG.session_ttl_minutes * 60

    def is_expired(self) -> bool:
        return time.time() > self.expires_at()

    def to_status(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "created_at": self.created_at,
            "expires_at": self.expires_at(),
            "seconds_remaining": max(0, int(self.expires_at() - time.time())),
            "dataset_name": self.dataset_name,
            "dataset_columns": self.dataset_columns,
            "history_count": len(self.history),
            "busy": self.busy,
        }


class SessionStore:
    def __init__(self) -> None:
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()

    def create(self) -> Session:
        with self._lock:
            self._evict_expired_locked()
            if len(self._sessions) >= CONFIG.max_sessions:
                raise HTTPException(
                    status_code=429,
                    detail=f"Maximum of {CONFIG.max_sessions} concurrent sessions reached. Please try again shortly.",
                )
            sid = uuid.uuid4().hex
            now = time.time()
            session = Session(session_id=sid, created_at=now, last_active=now)
            session.dir.mkdir(parents=True, exist_ok=True)
            self._sessions[sid] = session
            return session

    def get(self, session_id: str) -> Session:
        with self._lock:
            self._evict_expired_locked()
            session = self._sessions.get(session_id)
            if not session:
                raise HTTPException(status_code=404, detail="Session not found or expired. Please start a new session.")
            return session

    def delete(self, session_id: str) -> None:
        with self._lock:
            session = self._sessions.pop(session_id, None)
        if session:
            shutil.rmtree(session.dir, ignore_errors=True)

    def all_sessions(self) -> list[Session]:
        with self._lock:
            self._evict_expired_locked()
            return list(self._sessions.values())

    def _evict_expired_locked(self) -> None:
        expired = [sid for sid, s in self._sessions.items() if s.is_expired()]
        for sid in expired:
            session = self._sessions.pop(sid)
            shutil.rmtree(session.dir, ignore_errors=True)


STORE = SessionStore()


def _reaper_loop() -> None:
    while True:
        time.sleep(60)
        STORE.all_sessions()  # triggers eviction of expired sessions


threading.Thread(target=_reaper_loop, daemon=True).start()


def get_session(session_id: str) -> Session:
    session = STORE.get(session_id)
    session.touch()
    return session


def check_rate_limit(session: Session) -> None:
    now = time.time()
    window_start = now - 60
    session.request_timestamps = [t for t in session.request_timestamps if t >= window_start]
    if len(session.request_timestamps) >= CONFIG.rate_limit_per_minute:
        raise HTTPException(status_code=429, detail="Rate limit exceeded. Please wait a moment before sending another prompt.")
    session.request_timestamps.append(now)


# --------------------------------------------------------------------------
# Admin auth (session-based HTML login)
# --------------------------------------------------------------------------

# SESSION_SECRET should be set in production (for example in Render
# Environment Variables). A random fallback keeps local development working,
# but sessions will be invalidated when the process restarts.
SESSION_SECRET = os.getenv("SESSION_SECRET") or secrets.token_urlsafe(32)
SESSION_COOKIE_SECURE = os.getenv("SESSION_COOKIE_SECURE", "false").lower() == "true"


# --------------------------------------------------------------------------
# App
# --------------------------------------------------------------------------

app = FastAPI(title="AutoInsight")

app.add_middleware(
    SessionMiddleware,
    secret_key=SESSION_SECRET,
    session_cookie="autoinsight_admin",
    https_only=SESSION_COOKIE_SECURE,
    same_site="lax",
)


def require_admin(request: Request) -> str:
    username = request.session.get("admin_user")
    if not username:
        raise HTTPException(status_code=401, detail="Not authenticated")
    return str(username)

STATIC_DIR = Path(__file__).resolve().parent / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        return HTMLResponse("<h1>AutoInsight</h1><p>Frontend not found.</p>", status_code=500)
    return HTMLResponse(index_path.read_text(encoding="utf-8"))


@app.get("/api/config/public")
def public_config() -> dict[str, Any]:
    return {
        "max_upload_mb": CONFIG.max_upload_mb,
        "supported_extensions": sorted(SUPPORTED_EXTENSIONS),
        "session_ttl_minutes": CONFIG.session_ttl_minutes,
        "rate_limit_per_minute": CONFIG.rate_limit_per_minute,
    }


@app.post("/api/session")
def create_session() -> dict[str, Any]:
    session = STORE.create()
    return session.to_status()


@app.get("/api/session/{session_id}/status")
def session_status(session_id: str) -> dict[str, Any]:
    session = get_session(session_id)
    return session.to_status()


@app.delete("/api/session/{session_id}")
def end_session(session_id: str) -> dict[str, Any]:
    STORE.delete(session_id)
    return {"ok": True}


@app.post("/api/session/{session_id}/reset")
def reset_session(session_id: str) -> dict[str, Any]:
    """Clear the uploaded dataset and history but keep the session (and its TTL) alive."""
    session = get_session(session_id)
    shutil.rmtree(session.dir, ignore_errors=True)
    session.dir.mkdir(parents=True, exist_ok=True)
    session.dataset_path = None
    session.dataset_name = None
    session.dataset_columns = []
    session.history = []
    return session.to_status()


@app.post("/api/session/{session_id}/upload")
async def upload_dataset(session_id: str, file: UploadFile = File(...)) -> dict[str, Any]:
    session = get_session(session_id)
    if session.busy:
        raise HTTPException(status_code=409, detail="A previous request is still processing on this session.")

    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise HTTPException(status_code=400, detail=f"Unsupported file type '{suffix}'. Allowed: {allowed}")

    max_bytes = CONFIG.max_upload_mb * 1024 * 1024
    session.dir.mkdir(parents=True, exist_ok=True)
    dest = session.dir / f"dataset{suffix}"

    size = 0
    with dest.open("wb") as out:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > max_bytes:
                out.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(status_code=400, detail=f"File exceeds the {CONFIG.max_upload_mb} MB limit.")
            out.write(chunk)

    # Validate it actually parses as a usable dataset before accepting it.
    try:
        from ingestion.loader import load_dataset

        df = load_dataset(dest)
    except Exception as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Could not read dataset: {exc}") from exc

    session.dataset_path = dest
    session.dataset_name = file.filename
    session.dataset_columns = list(df.columns)
    session.history = []
    session.touch()
    return {
        "ok": True,
        "dataset_name": session.dataset_name,
        "rows": int(df.shape[0]),
        "columns": session.dataset_columns,
    }


def _run_pipeline_in_thread(session: Session, prompt: str, event_queue: "queue.Queue[dict]") -> None:
    def progress_callback(event: dict[str, Any]) -> None:
        event_queue.put({"type": "progress", **event})

    logger = RunLogger(progress_callback=progress_callback)
    # Point the logger's file at the session's own log directory.
    session.log_dir.mkdir(parents=True, exist_ok=True)
    logger.path = session.log_dir / logger.path.name

    with CONFIG_LOCK:
        provider = CONFIG.provider
        model = CONFIG.effective_model()

    try:
        initial_extra = {"chart_dir": session.chart_dir, "report_dir": session.report_dir}
        final_state = _run_workflow_with_overrides(str(session.dataset_path), prompt, provider, model, logger, initial_extra)
        event_queue.put({"type": "result", "state": _serialize_state(final_state)})
    except Exception as exc:  # noqa: BLE001
        event_queue.put({"type": "error", "message": str(exc)})
    finally:
        event_queue.put({"type": "done"})


def _run_workflow_with_overrides(file_path, prompt, provider, model, logger, extra: dict[str, Any]):
    """Thin wrapper around run_workflow that also seeds session-scoped output dirs."""
    from pathlib import Path as _Path

    from graph.workflow import build_workflow
    from config.settings import CACHE_DIR

    workflow = build_workflow()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    initial_state = {
        "file_path": str(_Path(file_path)),
        "user_prompt": prompt,
        "provider": provider,
        "model": model or "",
        "logger": logger,
        "errors": [],
        "status": "running",
        "llm_fallback_used": False,
        **extra,
    }
    return workflow.invoke(initial_state)


def _serialize_state(state: dict[str, Any]) -> dict[str, Any]:
    charts = state.get("visualization_report", {}).get("charts", [])
    serialized_charts = []
    for chart in charts:
        path = Path(chart.get("path", ""))
        serialized_charts.append({**chart, "filename": path.name})
    return {
        "status": state.get("status"),
        "llm_fallback_used": state.get("llm_fallback_used", False),
        "dataset_context": state.get("dataset_context", {}),
        "profile_quality": state.get("profile_report", {}).get("quality", {}),
        "analysis_decision": state.get("analysis_decision", {}),
        "visualization_decision": state.get("visualization_decision", {}),
        "insight_report": state.get("insight_report", {}),
        "charts": serialized_charts,
    }


@app.post("/api/session/{session_id}/analyze")
async def analyze(session_id: str, request: Request) -> StreamingResponse:
    session = get_session(session_id)
    if session.dataset_path is None:
        raise HTTPException(status_code=400, detail="Upload a dataset before asking a question.")
    if session.busy:
        raise HTTPException(status_code=409, detail="A previous request is still processing on this session.")
    check_rate_limit(session)

    body = await request.json()
    prompt = str(body.get("prompt", "")).strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="Prompt cannot be empty.")
    if len(prompt) > 500:
        raise HTTPException(status_code=400, detail="Prompt is too long (500 character limit).")

    session.busy = True
    event_queue: "queue.Queue[dict]" = queue.Queue()
    thread = threading.Thread(target=_run_pipeline_in_thread, args=(session, prompt, event_queue), daemon=True)
    thread.start()

    async def event_stream():
        try:
            while True:
                try:
                    event = await asyncio.get_event_loop().run_in_executor(None, event_queue.get, True, 1.0)
                except queue.Empty:
                    yield ": keep-alive\n\n"
                    continue
                if event["type"] == "done":
                    break
                if event["type"] == "result":
                    session.history.append({"prompt": prompt, "result": event["state"], "ts": time.time()})
                yield f"data: {json.dumps(event, default=str)}\n\n"
        finally:
            session.busy = False
            session.touch()

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.get("/api/session/{session_id}/charts/{filename}")
def get_chart(session_id: str, filename: str) -> FileResponse:
    session = get_session(session_id)
    path = session.chart_dir / filename
    if not path.exists() or path.parent != session.chart_dir:
        raise HTTPException(status_code=404, detail="Chart not found.")
    return FileResponse(path, media_type="text/html")


# --------------------------------------------------------------------------
# Admin panel
# --------------------------------------------------------------------------


@app.get("/admin/login", response_class=HTMLResponse)
def admin_login_page() -> HTMLResponse:
    return HTMLResponse(
        """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AutoInsight Admin Login</title>
    <style>
        * { box-sizing: border-box; }
        body {
            margin: 0;
            min-height: 100vh;
            display: grid;
            place-items: center;
            font-family: Arial, sans-serif;
            background: #f5f5f5;
        }
        .login-box {
            width: min(360px, calc(100% - 32px));
            padding: 28px;
            background: #fff;
            border: 1px solid #ddd;
            border-radius: 10px;
            box-shadow: 0 8px 30px rgba(0,0,0,.08);
        }
        h1 { margin: 0 0 22px; font-size: 22px; text-align: center; }
        label { display: block; margin: 12px 0 6px; font-size: 14px; }
        input {
            width: 100%;
            padding: 10px 12px;
            border: 1px solid #bbb;
            border-radius: 6px;
            font-size: 15px;
        }
        button {
            width: 100%;
            margin-top: 20px;
            padding: 11px;
            border: 0;
            border-radius: 6px;
            background: #222;
            color: white;
            font-size: 15px;
            cursor: pointer;
        }
        button:hover { background: #444; }
        .error {
            margin-bottom: 14px;
            padding: 10px;
            border-radius: 6px;
            background: #fee;
            color: #a00;
            font-size: 14px;
        }
    </style>
</head>
<body>
    <main class="login-box">
        <h1>AutoInsight Admin</h1>
        <form method="post" action="/admin/login">
            <label for="username">Username</label>
            <input id="username" name="username" type="text" autocomplete="username" required>

            <label for="password">Password</label>
            <input id="password" name="password" type="password" autocomplete="current-password" required>

            <button type="submit">Log in</button>
        </form>
    </main>
</body>
</html>
"""
    )


@app.post("/admin/login")
def admin_login(
    request: Request,
    username: str = Form(...),
    password: str = Form(...),
):
    admin_user = os.getenv("ADMIN_USERNAME", "admin")
    admin_pass = os.getenv("ADMIN_PASSWORD", "changeme")

    correct_user = secrets.compare_digest(username, admin_user)
    correct_pass = secrets.compare_digest(password, admin_pass)

    if not (correct_user and correct_pass):
        return HTMLResponse(
            """
<!DOCTYPE html>
<html>
<head><title>Login failed</title></head>
<body style="font-family:Arial,sans-serif;padding:40px;">
    <h2>Invalid username or password</h2>
    <p><a href="/admin/login">Try again</a></p>
</body>
</html>
""",
            status_code=401,
        )

    request.session.clear()
    request.session["admin_user"] = username

    return RedirectResponse(url="/admin", status_code=303)


@app.post("/admin/logout")
def admin_logout(request: Request) -> RedirectResponse:
    request.session.clear()
    return RedirectResponse(url="/admin/login", status_code=303)


@app.get("/admin", response_class=HTMLResponse)
def admin_page(request: Request) -> HTMLResponse:
    # The browser-facing admin page redirects to the login form instead of
    # returning JSON {"detail": "Not authenticated"}.
    if not request.session.get("admin_user"):
        return RedirectResponse(url="/admin/login", status_code=303)

    admin_path = STATIC_DIR / "admin.html"
    if not admin_path.exists():
        return HTMLResponse("<h1>Admin</h1><p>Admin frontend not found.</p>", status_code=500)
    return HTMLResponse(admin_path.read_text(encoding="utf-8"))


@app.get("/admin/api/config")
def admin_get_config(_: str = Depends(require_admin)) -> dict[str, Any]:
    with CONFIG_LOCK:
        return {
            "provider": CONFIG.provider,
            "model": CONFIG.model,
            "effective_model": CONFIG.effective_model(),
            "max_sessions": CONFIG.max_sessions,
            "session_ttl_minutes": CONFIG.session_ttl_minutes,
            "rate_limit_per_minute": CONFIG.rate_limit_per_minute,
            "max_upload_mb": CONFIG.max_upload_mb,
            "providers_available": ["groq", "gemini", "ollama_cloud", "ollama_local"],
            "api_keys_present": {
                "GROQ_API_KEY": bool(os.getenv("GROQ_API_KEY")),
                "GEMINI_API_KEY": bool(os.getenv("GEMINI_API_KEY")),
                "OLLAMA_API_KEY": bool(os.getenv("OLLAMA_API_KEY")),
            },
        }


@app.post("/admin/api/config")
async def admin_update_config(request: Request, _: str = Depends(require_admin)) -> dict[str, Any]:
    body = await request.json()
    with CONFIG_LOCK:
        if "provider" in body and body["provider"] in {"groq", "gemini", "ollama_cloud", "ollama_local"}:
            CONFIG.provider = body["provider"]
        if "model" in body:
            CONFIG.model = str(body["model"] or "")
        if "max_sessions" in body:
            CONFIG.max_sessions = max(1, min(50, int(body["max_sessions"])))
        if "session_ttl_minutes" in body:
            CONFIG.session_ttl_minutes = max(1, min(240, int(body["session_ttl_minutes"])))
        if "rate_limit_per_minute" in body:
            CONFIG.rate_limit_per_minute = max(1, min(120, int(body["rate_limit_per_minute"])))
        if "max_upload_mb" in body:
            CONFIG.max_upload_mb = max(1, min(200, int(body["max_upload_mb"])))
    return admin_get_config(_)


@app.get("/admin/api/sessions")
def admin_list_sessions(_: str = Depends(require_admin)) -> dict[str, Any]:
    active = [s.to_status() for s in STORE.all_sessions()]
    past = []
    for session_dir in sorted(WEB_DATA_DIR.glob("*")):
        if not session_dir.is_dir():
            continue
        log_dir = session_dir / "logs"
        if log_dir.exists():
            for log_file in sorted(log_dir.glob("*.log")):
                past.append({"session_id": session_dir.name, "log_file": log_file.name})
    return {"active_sessions": active, "log_files": past}


@app.get("/admin/api/sessions/{session_id}/logs/{log_file}")
def admin_get_log(session_id: str, log_file: str, _: str = Depends(require_admin)) -> str:
    path = WEB_DATA_DIR / session_id / "logs" / log_file
    if not path.exists() or path.parent != (WEB_DATA_DIR / session_id / "logs"):
        raise HTTPException(status_code=404, detail="Log not found.")
    return path.read_text(encoding="utf-8")


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})