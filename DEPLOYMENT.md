# Deploying AutoInsight to Hugging Face Spaces

This app is a single FastAPI service (`app.py`) that serves:
- the chat frontend at `/`
- the JSON/SSE API under `/api/...`
- the admin panel at `/admin` (HTTP Basic auth)

It's containerized with the included `Dockerfile`, so use a **Docker Space**.

## 1. Create the Space

1. Go to https://huggingface.co/new-space
2. Pick an owner + name (e.g. `autoinsight`)
3. **SDK: Docker** → template "Blank"
4. Visibility: Public or Private, your choice
5. Create the Space (it starts empty)

## 2. Push the code

```bash
git clone https://huggingface.co/spaces/<your-username>/<space-name>
cd <space-name>

# copy the entire project into this folder (app.py, static/, main.py, all
# the package folders: analytics/ cleaning/ config/ decision/ graph/
# ingestion/ insights/ llm/ profiling/ utils/ visualization/, requirements.txt,
# Dockerfile)

git add .
git commit -m "Deploy AutoInsight"
git push
```

The Space will start building automatically. Build logs are visible in the
Space's "Logs" tab.

## 3. Set secrets (Settings → Variables and secrets)

Add these as **Secrets** (not plain variables, since they're credentials):

| Name | Required | Notes |
|---|---|---|
| `GROQ_API_KEY` | if using Groq (default provider) | from console.groq.com |
| `GEMINI_API_KEY` | if using Gemini | from Google AI Studio |
| `OLLAMA_API_KEY` | if using Ollama Cloud | from ollama.com |
| `ADMIN_USERNAME` | recommended | defaults to `admin` |
| `ADMIN_PASSWORD` | **required** | defaults to `changeme` — you must override this before going live |

After adding secrets, restart the Space (Settings → Factory reboot, or just
push a trivial commit) so the container picks them up.

## 4. Verify

- Open the Space URL → you should see the chat interface.
- Upload a small CSV and ask a question; you should see streaming progress
  bubbles, then the report + charts.
- Visit `<space-url>/admin`, log in with your admin credentials, confirm the
  provider/model, and check "API keys detected" shows the keys you set.

## 5. Operational notes

- **Storage is ephemeral.** Free/basic HF Spaces containers can restart
  (e.g. on redeploy, or after periods of inactivity on some tiers), which
  wipes `outputs/` (session data, chart/report cache) since nothing is
  written to a persistent volume by default. That's fine for this app's
  design (sessions are meant to be short-lived), but don't expect the
  `outputs/cache` dataset cache to survive a restart. If you need it to
  persist, enable a Space **Persistent Storage** volume and point
  `CACHE_DIR`/`WEB_DATA_DIR` at it (see `config/settings.py` and
  `WEB_DATA_DIR` in `app.py`).
- **Concurrency**: the admin panel's "max concurrent sessions" (default 5)
  and "session TTL" (default 30 min) are enforced in-memory by the single
  running container. If you scale to multiple replicas, sessions won't be
  shared across them — stick to a single replica for this app's current
  design, or move session state to Redis/a database if you need to scale
  out.
- **CPU-only**: `sklearn`'s `RandomForestRegressor`/`KMeans`/`IsolationForest`
  calls are CPU-bound and run synchronously inside the pipeline thread; on
  the free CPU tier, very large uploads (tens of thousands of rows) will
  take longer. The 25 MB upload cap (configurable in the admin panel) keeps
  this bounded.
- **Logs**: each session's full run log (including the raw LLM prompts/
  responses) is written under `outputs/web_sessions/<session_id>/logs/` and
  is browsable from the admin panel. These can contain the literal dataset
  preview rows sent to the LLM — treat them as sensitive if your dataset is.

## 6. Local run (before deploying)

```bash
pip install -r requirements.txt
export GROQ_API_KEY=...      # or GEMINI_API_KEY / OLLAMA_API_KEY
export ADMIN_PASSWORD=some-strong-password
uvicorn app:app --host 0.0.0.0 --port 7860 --reload
```

Then open http://localhost:7860 (chat) and http://localhost:7860/admin
(admin panel).
