# **Live Demo:** [https://autoinsight-a-data-analytics-agent.onrender.com](https://autoinsight-a-data-analytics-agent.onrender.com)

> ⏳ **This is hosted on Render's free tier, so the instance spins down after periods of inactivity.** The first request after idle time can take **30–60 seconds** to wake the container back up — this is normal, not a bug. Once it's awake, it responds normally for the rest of your session.

**Limitations of the hosted demo:**
- **Cold starts.** As above — the first load (or the first request after ~15 minutes of inactivity) is slow while Render spins the container back up.
- **Free-tier LLM limits.** The demo runs on Groq's free tier, which has real per-model rate/token limits (RPM, TPM, RPD). Under concurrent traffic from multiple visitors, some requests may fall back to the deterministic (non-LLM) path — the pipeline still completes and produces a full report, just without LLM-written reasoning for that step.
- **Ephemeral storage.** Render's free web service has no persistent disk. Uploaded datasets, the on-disk cache, and session outputs are wiped on every restart/redeploy. Don't rely on it to keep anything long-term.
- **Session caps.** To keep the free instance stable, the app enforces a max of 5 concurrent sessions and a 30-minute session timeout (configurable from the admin panel, not from the public UI).
- **Single instance, no horizontal scaling.** Session state lives in the process memory of one container. It's fine for demo/evaluation traffic, not for production load.
- **Upload size cap.** 25 MB per dataset, enforced both client-side and server-side.

---

![Web Interface](./docs/Web0.PNG)

![Chat Box](./docs/Web1.PNG)

![Dataset Processing](./docs/Web2.PNG)

![Analytics](./docs/Web3.PNG)

![Visualization](./docs/Web4.PNG)

---

# AutoInsight

**AutoInsight** is an autonomous data analysis pipeline that accepts a raw dataset and an analytics question or prompt, then runs a full analysis — dataset understanding, cleaning, profiling, analytics, visualization, and insight generation — without any manual configuration. It uses an LLM as a decision-maker at four distinct stages to choose the right preparation strategy, analysis goal, chart strategy, and narrative for the specific dataset and question it's given.

## What exactly this project does

CLI usage:

```bash
python main.py --file dataset/dataset_name.csv --prompt "a specific prompt or a question related to the insight that you want to know from this dataset"
```

Web usage: upload a dataset once in the browser UI, then ask it as many questions as you want — the dataset is only profiled and cleaned once and reused (see **Caching**, below).

AutoInsight will:

1. Load and validate the dataset
2. Ask an LLM to plan the dataset: a 5–10 line dataset summary, a profiling checklist, safe column renames/standardizations, which columns are relevant to *this specific prompt*, and the requested top-N (if any)
3. Run a standardized cleaning pipeline (always-on fixes + the LLM-approved renames/standardization), keeping the full cleaned dataset intact while building a prompt-specific analysis view
4. Profile the prepared data — types, distributions, correlations, semantic roles — using the LLM-chosen profiling checklist
5. Ask an LLM to choose exactly one of six supported analysis goals and the exact columns to run it on
6. Run the corresponding fixed + variable analytics, plus supported ML tasks (clustering, anomaly detection, regression) when the goal and dataset size qualify
7. Ask an LLM to choose readable chart types for the results (with server-side cardinality validation, so a chart with 500 unique x-values is rejected before it's ever rendered unreadable)
8. Render the charts as interactive Plotly HTML
9. Ask an LLM to write a business-level insight report from the analytics results
10. Save a JSON report and a formatted HTML report to `outputs/`

Every one of those four LLM calls has its own task-specific prompt and its own deterministic, rule-based fallback — if any single call fails or returns something that doesn't validate, only *that* stage falls back; everything before and after it is unaffected.

Due to free-tier LLM usage limits, a size limit of 25 MB is enforced on the dataset used for analysis.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│         main.py (CLI)              │      app.py (FastAPI + Web UI)  │
└───────────────────────┬─────────────────────────┬────────────────────┘
                        │                          │
                        ▼                          ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    graph/workflow.py (LangGraph)                      │
│                                                                       │
│  ingestion → dataset_understanding → cleaning → profiling            │
│      → analysis_decision → analytics → visualization_decision        │
│      → visualization → insights → END                                │
│                                                                       │
│  (fixed, code-defined edges — not LLM-chosen routing.                │
│   Each stage's own LLM call can fail independently and fall back     │
│   without affecting any other stage.)                                │
└─────────────────────────────────────────────────────────────────────┘

Four task-specific LLM decision points (decision/decision_node.py + decision/prompts.py):
  ┌────────────────────────┐  ┌────────────────────┐  ┌───────────────────────┐  ┌────────────────┐
  │ dataset_understanding  │  │ analysis_decision   │  │ visualization_decision │  │ insights        │
  │ (profiling checklist,  │  │ (1 of 6 goals +      │  │ (chart types + axes,   │  │ (business report │
  │  renames, relevant     │  │  concrete columns)   │  │  cardinality-checked)  │  │  from results)   │
  │  columns, top_n)       │  │                      │  │                       │  │                  │
  └────────────────────────┘  └────────────────────┘  └───────────────────────┘  └────────────────┘
           each backed by its own Pydantic schema + its own deterministic fallback

Data layer:
  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐
  │  profiler.py │  │ cleaning_    │  │ analytics_   │  │ visualization│  │  utils/      │
  │  (semantic   │  │ node.py      │  │ node.py      │  │ _node.py     │  │  cache.py    │
  │   roles)     │  │              │  │              │  │              │  │  (content-   │
  └──────────────┘  └──────────────┘  └──────────────┘  └──────────────┘  │  hash cache) │
                                                                            └──────────────┘

Web layer (app.py, static/index.html, static/admin.html):
  Session store (create / upload / analyze / reset / delete, 30-min TTL, max 5 concurrent)
      → SSE progress stream (logger.progress() events) consumed live by the chat UI
      → per-session chart_dir / report_dir so concurrent sessions never collide
      → admin panel (HTTP Basic auth): provider/model, rate limits, session limits,
        past-session log viewer
```

### Core Design

The **profiler** is the only layer that knows anything about the dataset's content. It assigns `semantic_roles` (measure columns, dimension columns, datetime columns, identifier columns) based on column names and data types. Every downstream layer — the decision node, analytics, visualization, insight generation — reads only from `semantic_roles`. No hardcoded column names or domain keywords exist outside the profiler and the dataset-understanding stage. This makes the system fully generalizable across any tabular dataset.

The **dataset-understanding stage** is what makes this generalizable *per prompt*, not just per dataset: the same file can be asked five different questions, and each question gets its own relevant-column set, its own top-N, and its own profiling checklist — without ever hardcoding a dataset's domain.

---

## Pipeline Stages

### 1. Ingestion (`ingestion/loader.py`)

Loads the file into a pandas DataFrame. Supported formats: `.csv`, `.xlsx`, `.xls`, `.json`. Validates file path, size limit (25 MB default), and extension. Content-hashed for the caching layer.

### 2. Dataset Understanding (`decision/decision_node.py` → `make_dataset_understanding`)

The first LLM call. Given only the column names and a small (6-row) data preview plus the user's prompt, the LLM returns:

- A 5–10 line plain-language dataset summary (used as context for every later prompt)
- A profiling checklist (which of the 12 profiling steps actually matter for this dataset)
- Safe column renames and standardization/transformation instructions
- Which columns are relevant to *this specific prompt*, and which can be excluded from the analysis view
- The requested top-N (e.g. "top 10 cities" → `top_n: 10`), propagated all the way through analytics and the compaction layer so it's never silently truncated to a smaller default

### 3. Cleaning (`cleaning/cleaning_node.py`)

Two layers:

- **Fixed cleaning** (always runs): remove empty rows/columns, normalize column names, drop exact duplicates, basic type correction, missing value report
- **LLM-approved standardization**: applies the renames/transformations from the dataset-understanding stage, with collision checks and a rename report

The full cleaned dataset is preserved; a separate **prompt-specific analysis view** excludes irrelevant columns for *this* question without ever dropping them from the underlying cleaned data — so a follow-up question on the same dataset can use a different relevant-column set.

### 4. Profiling (`profiling/profiler.py`)

Runs the LLM-chosen subset of 12 profiling steps in a single pass:

| Step | What it computes |
|---|---|
| Shape | Row/column count, memory usage, column names |
| Column type detection | `numeric`, `categorical`, `datetime`, `id_like`, `text`, `boolean` |
| Missing value profiling | Count and % missing per column |
| Duplicate profiling | Exact duplicate rows |
| Cardinality profiling | Low/high cardinality flags |
| Numeric statistical profiling | Mean, median, std, min, max, Q1, Q3, skewness, outlier % |
| Categorical profiling | Top-5 value counts, dominant value % |
| Datetime profiling | Date range, valid date % |
| Outlier profiling | IQR-based outlier detection per numeric column |
| Relationship profiling | Pearson correlations, top-8 pairs |
| Prompt relevance profiling | Which columns match terms in the user prompt (with synonym expansion — see below) |
| Aggregation previews | Monthly trend preview + top-category preview (single pass — no second profiling round) |

The profiler also assigns `semantic_roles`:

- **measure_columns**: numeric columns that are not identifiers, sorted by keyword priority (e.g. `sales`, `profit`, `amount` rank higher)
- **dimension_columns**: low-cardinality categorical columns, sorted by dimension keywords (e.g. `region`, `category`, `segment`)
- **datetime_columns**: parsed date/time columns
- **identifier_columns**: ID-like columns excluded from all analysis

Membership in these categories is driven by column **type and cardinality**, not by keyword matching — keywords only affect display/sort priority. This means the classification itself doesn't break on non-English or unconventionally named columns (`col_a`, `varX`); only the tie-break ordering is less informative in that case. A quality score (0–100) is computed from missing values, duplicate ratio, type coverage, and outlier presence.

### 5. Analysis Decision (`decision/decision_node.py` → `make_analysis_decision`)

The second LLM call. Given the dataset summary, a data preview, and the profile, the LLM chooses **exactly one of six supported analysis goals** and the concrete columns to run it on: `descriptive_summary`, `category_comparison`, `time_trend`, `correlation_analysis`, `segmentation`, `prediction`.

### 6. Analytics (`analytics/analytics_node.py`)

Two layers:

- **Fixed analytics** (always runs): dataset summary, numeric `describe()`, categorical entry counts, categorical aggregates (count/sum/mean per dimension×measure pair), distribution analysis (skewness/kurtosis), correlation matrix, prompt-focused column list
- **Variable analytics** (driven by the analysis decision): category comparison, time trend, correlation analysis
- **ML tasks** (driven by goal): anomaly detection (IsolationForest), clustering (KMeans), regression prediction (RandomForest) — only when the goal and dataset size qualify

### 7. Visualization Decision (`decision/decision_node.py` → `make_visualization_decision`)

The third LLM call. Chooses chart types, axes, and columns from the completed analysis. Every proposed chart is validated server-side before rendering — a bar/pie chart proposed against a column with unreasonably high cardinality is rejected with a logged reason instead of being rendered unreadable.

### 8. Visualization (`visualization/visualization_node.py`)

Generates interactive Plotly HTML charts. Supported types: `histogram`, `boxplot`, `bar_chart`, `line_chart`, `scatterplot`, `heatmap`, `pie_chart`, `area_chart`, `pairplot`, `missing_value_chart`. Charts are saved to `outputs/charts/` (or a per-session directory when running via the web app).

### 9. Insights (`insights/insight_node.py`)

The fourth LLM call. Sends a token-optimized prompt containing compact versions of the profile, analytics, categorical aggregates, and chart summary. The LLM writes a structured JSON insight report with: executive summary, key findings, data quality notes, visualization explanations, ML findings, limitations, and recommended next questions. Falls back to a deterministic summary (built directly from the computed analytics, not a generic apology) if the LLM call fails. Saved as both `latest_report.json` and a formatted `latest_report.html`.

---

## Caching

Every dataset is content-hashed on ingestion. The dataset-understanding output, the cleaned dataframe, and the profile report are all cached under `outputs/cache/` keyed by that hash. Asking a second, different question about a dataset you've already uploaded skips re-profiling and re-cleaning entirely — only the analysis/visualization/insight stages re-run against the (still-relevant-column-aware) cached data. This is what lets the web UI support multiple prompts against a single upload.

---

## LLM Usage and Prompt Design

AutoInsight uses four **separate, task-specific prompts** — not one generic prompt reused four times. Each has its own schema, its own JSON template with real column names (not pipe-separated placeholders), and its own fallback:

| Role | Called | Purpose |
|---|---|---|
| `dataset_understanding` | 1× per new dataset (cached after) | Profiling checklist, renames, relevant columns, top-N |
| `analysis_decision` | 1× per prompt | Pick 1 of 6 analysis goals + concrete columns |
| `visualization_decision` | 1× per prompt | Chart types + axes for the completed analysis |
| `insights` | 1× per prompt | Business-level narrative from the analytics results |

Token-efficiency measures applied to every prompt:

- Data preview capped at 6 rows (`DATA_HEAD_ROWS_FOR_LLM` in `config/settings.py`)
- `compact_analytics_for_llm()` strips monthly trend arrays to start/end/peak/trough, keeps only top-3 rows from categorical aggregates, drops kurtosis, limits correlation pairs to 6
- Categorical `top_values` capped at 5 entries per column
- `categorical_aggregates` passes `count`, `sum`, and `mean` per dimension×metric pair with a neutral note; the LLM is instructed to use `mean` for rate metrics and `sum` for additive metrics — no domain-specific rules, it infers the correct aggregation from `semantic_roles`
- Every Groq call sets an explicit `max_completion_tokens` cap (see **Problems We Faced and Solved**, below, for why this matters more than it sounds)

---

## LLM Providers (Free tier)

| Provider | Config key | Default model | Notes |
|---|---|---|---|
| Groq | `groq` | `openai/gpt-oss-120b` | `llama-3.3-70b-versatile` |
| Google Gemini | `gemini` | `gemini-2.5-flash-lite` | |
| Ollama Cloud | `ollama_cloud` | `gpt-oss:120b` | |
| Ollama (local) | `ollama_local` | — | requires a local Ollama server |


**Required environment variables** (set in `.env`, shell, or the deployment platform's secrets):

```bash
GROQ_API_KEY=your_groq_key
GEMINI_API_KEY=your_gemini_key      # if using Gemini
OLLAMA_API_KEY=your_ollama_key      # if using Ollama Cloud
```

**Python version**: 3.11+

**Key dependencies**: `pandas`, `numpy`, `scikit-learn`, `plotly`, `langgraph`, `pydantic`, `groq`, `google-genai`, `ollama`, `openpyxl`, `xlrd`, `fastapi`, `uvicorn`

---

## Output Structure

```
outputs/
  cache/                          ← content-hashed dataset context / cleaned df / profile
  charts/
    01_bar-chart.html
    02_histogram.html
    ...
  reports/
    latest_report.json
    latest_report.html
  web_sessions/                   ← web app only: one folder per session
    <session_id>/
      dataset.csv
      charts/
      reports/
      logs/

logs/
  run_2026_07_05_151207.log       ← full run log with every LLM prompt and response
```

The log file contains complete request/response blocks for every LLM call, including structured `[PROGRESS]` events, making it trivial to debug exactly what each stage received and returned.

---

## Web Deployment

`app.py` wraps the same pipeline in a FastAPI service:

- **Session-based**, not stateless: upload a dataset once, ask it multiple questions — the second question reuses the cache instead of re-profiling from scratch
- **Streaming progress**: the pipeline's `logger.progress()` events are pushed to the browser over Server-Sent Events as each stage starts/completes, instead of the UI going silent for 10+ seconds
- **Isolation**: each session gets its own `chart_dir`/`report_dir`, so concurrent users' outputs never collide
- **Limits**: 30-minute session TTL, max 5 concurrent sessions, per-session rate limiting — all adjustable at runtime from the admin panel, not just at deploy time
- **Admin panel** (`/admin`, HTTP Basic auth): change provider/model, rate limits, session limits, and browse past session logs, without redeploying

---

## Problems Faced and Solved

This project went through two rounds of hardening: an initial round fixing dataset-specific pipeline bugs and rebuilding the architecture around task-specific prompts, then a second round fixing issues that only surfaced once the app was running as a multi-user web service against a real free-tier LLM provider.

### Round 1 — Pipeline correctness and architecture

| Problem | Root cause | Fix |
|---|---|---|
| `'dict' object has no attribute 'columns'` on the profiling-stage decision | A stale code path in the old single-decision-node design that hadn't been reached by an earlier partial fix | Replaced the single reused decision prompt with four task-specific decision functions, each operating on typed, validated state — the ambiguous "dict vs DataFrame" code path no longer exists |
| `cleaning_strategy` schema validation failures (LLM returned `["handle_outliers"]` instead of `CleaningAction` objects) | The LLM was asked to freely author a cleaning strategy inside a generic decision prompt with a loosely-specified schema | Eliminated the LLM-authored cleaning strategy entirely — cleaning is now a standardized fixed pipeline plus LLM-approved column renames/transformations from the new dataset-understanding stage, which has a much narrower, easier-to-satisfy schema. This class of bug is now structurally impossible |
| Top-N requests (e.g. "top 10 cities") silently truncated to top-3/top-5 | `compact_analytics_for_llm()` had hardcoded truncation limits with no way to know what the user actually asked for | The dataset-understanding stage now extracts the requested top-N from the prompt and threads it through analytics and the compaction layer |
| `prompt_relevance` matching failed on prompts like *"affected by AI-driven automation"* against columns like `tasks_automated_percentage` | Relevance matching was pure exact-token overlap | Added semantic synonym expansion so paraphrased prompts still match the right columns |
| `semantic_roles` misclassifying columns on non-English/unconventional names | Role assignment leaned on English keyword lists | Role *membership* was already driven by column type + cardinality, not keywords — keywords only affected sort order. Verified this holds and documented it explicitly rather than leaving it as an assumed limitation |
| No caching between runs — every prompt re-profiled and re-cleaned from scratch | No persistence layer | Added content-hash caching of dataset context, cleaned dataframe, and profile report under `outputs/cache/` |
| No progress feedback during a 10+ second run | Nothing wrote to the UI/terminal between stage boundaries | Added structured `logger.progress()` events at every stage transition, later wired into the SSE stream for the web app |
| Charts could render unreadable (e.g. a bar chart with 500 unique x-values) | Chart type/axis choice had no readability check | Added server-side cardinality validation before rendering; oversized charts are skipped with a logged reason instead of rendered |
| Report output was JSON-only, unusable for non-technical stakeholders | No formatted output path | Added a generated HTML report alongside the JSON report |

### Round 2 — Making it work as a real multi-user web service

| Problem | Root cause | Fix |
|---|---|---|
| `KeyError: 'decision_report'` crashing the cleaning stage | A prior partial fix hadn't been deployed into the running codebase | Verified the fix was actually present, then hardened every stage's access to `decision_report` with `.get(...) or {}` so a missing key can never crash a run again, regardless of deployment state |
| LLM responses with harmless extra fields (e.g. `"confidence": 0.9`) triggering unnecessary fallback | Every Pydantic schema used `extra="forbid"`, rejecting the entire response for one unexpected key | Changed to `extra="ignore"` across all decision/insight schemas — verified this eliminated spurious validation failures without weakening the schema's required fields |
| Concurrent web sessions overwriting each other's charts/reports | Chart and report output paths were process-global constants | Added optional per-session `chart_dir`/`report_dir` overrides, defaulting to the original global paths for CLI use, so the web backend can isolate every session |
| Bare `413 Request Entity Too Large` from Groq, even on small prompts | `max_completion_tokens` was never set on the Groq call. Groq's free-tier TPM accounting counts *prompt tokens + the requested max output tokens*, not just what's generated — an unset value lets the SDK default to a very large ceiling that alone can exceed the TPM budget | Set an explicit, modest `max_completion_tokens` cap on every Groq (and Gemini) call |
| The same 413 persisting on `groq/compound` specifically | `groq/compound` is an agentic tool-orchestration model, not a plain chat-completion model — it doesn't reliably honor `response_format: json_object` | Added explicit provider/model validation that rejects known-incompatible Groq models with a clear, actionable error instead of a confusing API failure |
| `llama-3.3-70b-versatile` decommissioned by Groq | Provider-side deprecation, unrelated to this codebase | Migrated the default Groq model to `openai/gpt-oss-120b`, Groq's documented recommended replacement |
| Occasional genuine `429` rate-limit errors under concurrent free-tier load | Free tier RPM (as low as 30/min) can legitimately be hit with multiple simultaneous sessions | Added a bounded retry-with-backoff (2 attempts, exponential) specifically for `429` responses, before falling back to the deterministic path |
| Data preview / profile payloads larger than they needed to be for low-TPM free-tier models | No explicit trimming beyond what each function author decided individually | Reduced data-preview rows (10→6) and categorical `top_values` (8→5) as defense-in-depth, independent of the `max_completion_tokens` fix |

---

## Test Runs — Four Datasets (pre-refactor, captured on the original architecture)

The runs below were captured **before** the Round 1 architecture rewrite above, on the original single-decision-node design. They're kept here because they're the evidence base for several of the fixes in the table above (the `cleaning_strategy` schema bug, the Top-N truncation, the `'dict' object has no attribute 'columns'` bug), and because the insight-quality findings are still a useful reference for what the pipeline is capable of. Every structural bug identified in these runs has since been fixed as described above — they're not still open issues.

---

### Run 1 — AI Impact on Jobs
**Dataset**: [AI Impact on Jobs and Layoff Risk](https://www.kaggle.com/datasets/shivasingh4945/ai-impact-on-jobs-and-layoff-risk-dataset)
**Command**: `python main.py --file dataset\ai_impact.csv --prompt "Which industries are most affected by AI-driven automation?"`

**What happened:**
- Dataset: 20,000 rows, 16 columns, Quality Score 100/100, zero missing values
- Profiling completed in 1 second. The profile correctly identified `industry`, `job_role`, `layoff_risk` as dimension columns and `tasks_automated_percentage`, `routine_task_percentage`, etc. as measure columns
- **Decision 1 (profiling stage)**: The LLM correctly identified the domain as `operations` and goal as `correlation`. It returned a valid response conceptually — but it formatted `cleaning_strategy` as a plain string `["handle_outliers"]` instead of a list of `CleaningAction` objects. Pydantic rejected this with a validation error and the fallback fired. *(Fixed in Round 1 — see above.)*
- **Decision 2 (cleaning stage)**: LLM succeeded. Correctly chose `category_comparison` on `[industry, tasks_automated_percentage]` with a bar chart — exactly the right strategy for this prompt
- **Decision 3 (analytics stage)**: LLM succeeded. Routed to `visualization`
- **Decision 4 (visualization stage)**: LLM succeeded. Routed to `insights`
- **Insight generation**: Succeeded. The LLM correctly used `mean` (not `sum`) for `tasks_automated_percentage` since it is a percentage rate, not an additive metric — demonstrating that the sum/mean reasoning rule in the prompt is working
- **Insight quality**: Good. Found that Manufacturing (37.97% mean) and Finance (37.53% mean) lead in automation rate. Correctly distinguished that Telecom had the highest absolute sum (95,038) but that mean is more appropriate for comparing rates across industries with different sample sizes. Recommended follow-ups were relevant and actionable

---

### Run 2 — iPhone Resale Prices
**Dataset**: [E-Commerce iPhone Resale and Market Intelligence](https://www.kaggle.com/datasets/jahnavikachhia23/e-commerce-iphone-resale-and-market-intelligence)
**Command**: `python main.py --file dataset\Iphone_sale.csv --prompt "Compare resale prices across US states using the us_state column"`

**What happened:**
- Dataset: 2,371 rows, 16 columns, Quality Score 82/100 (some columns had high missing rates)
- **Decision 1 (profiling stage)**: LLM correctly identified `sales` domain and `comparison` goal. Correctly named `us_state` and `price` as the relevant columns. However it again returned `cleaning_strategy` as a plain string `["handle_missing_values"]` instead of a `CleaningAction` object, triggering the fallback. The fallback correctly advanced to cleaning. *(Fixed in Round 1.)*
- **Decision 2 (cleaning stage)**: LLM succeeded. Chose `category_comparison` on `[us_state, price]` with a bar chart — precisely what the prompt asked for
- **Decisions 3 and 4**: Both succeeded cleanly. Correct routing
- **Insight generation**: Succeeded. Found California ($612.82 mean, $180,169 total), Texas ($281.63 mean, $188,690 total), New Jersey ($484.10 mean). Correctly flagged the data quality issue (some columns >90% missing). The insight correctly used both mean and sum for comparison — California leads by average price, Texas leads by total volume
- **Insight quality**: Strong. The LLM correctly navigated the count/sum/mean distinction without confusion and produced business-relevant findings. The executive summary was slightly contradictory (claimed CA has highest avg price but then said TX has lowest among "top 3" — accurate but confusingly phrased)

---

### Run 3 — Apple Global iPhone Sales
**Dataset**: [Apple Global Product Sales Dataset](https://www.kaggle.com/datasets/ashyou09/apple-global-product-sales-dataset)
**Command**: `python main.py --file dataset\apple_global_sales_dataset.csv --prompt "Find me top 10 cities of Iphone Sales"`

**What happened:**
- Dataset: 11,500 rows, 27 columns, Quality Score 90/100
- This is the only run where **all four decision LLM calls succeeded** and no fallback fired
- **Decision 1 (profiling stage)**: LLM correctly identified `sales` domain and `comparison` goal. Correctly named `city` and `revenue_usd` as the target columns. Cleaning strategy was correctly formatted as a `CleaningAction` object with `columns` array — no validation error
- **Decision 2 (cleaning stage)**: Succeeded. Maintained focus on `city` × `revenue_usd` comparison
- **Decisions 3 and 4**: Both succeeded
- **Insight generation**: Succeeded. Top 3 cities: Singapore ($394,299 total, $1,663 avg), Hamilton ($130,693 total, $2,562 avg), Kowloon ($127,254 total, $3,635 avg). Correctly used `sum` (additive revenue metric). Kowloon has the highest per-unit revenue despite lower total volume — a non-obvious finding the LLM picked up from the mean vs sum distinction
- **Insight quality**: The prompt asked for top 10 cities but the insight only reported top 3, because `compact_analytics_for_llm()` hardcoded a top-3/top-5 truncation regardless of what the user asked for. *(Fixed in Round 1 — top-N is now extracted from the prompt and threaded through analytics and compaction.)*

---

### Run 4 — Student Performance
**Dataset**: [Student Performance Analytics Dataset](https://www.kaggle.com/datasets/borovai0/student-performance-analytics-dataset)
**Command**: `python main.py --file dataset\student_performance_data.csv --prompt "What factors influenced Students performance most"`

**What happened:**
- Dataset: Quality Score 100/100, zero missing values
- **Decision 1 (profiling stage)**: LLM decision failed with `'dict' object has no attribute 'columns'`. *(Fixed in Round 1 — this code path no longer exists in the rewritten decision architecture.)*
- All subsequent decisions used the fallback, which produced a valid correlation-oriented strategy
- **Insight generation**: Succeeded. Found final exam score (r=0.689) and assignment score (r=0.397) as the strongest performance predictors. Found internet access correlates with higher final exam scores (65.6 vs 64.3 mean). Found grade B students scored 81.6 vs 63.2 for grade C students on final exams
- **Insight quality**: Moderate. The LLM found real correlations from the analytics data. However the executive summary mixed up what "most influenced" means — it reported correlation coefficients as if they were the direct answer, but the correlations shown are between exam components (final_exam vs overall_score), which is circular. The system correctly found strong numeric relationships but needed a better `analysis_goal` of `correlation` rather than the fallback's `summary` to surface the right variables

---

## Pros and Cons of the system

### Pros

**Fully autonomous end-to-end pipeline**
Drop a CSV and a question and get a complete analysis. No configuration files, no column mapping, no schema definition required. Works on any tabular dataset across any domain.

**LLM as a stateful controller, not a data processor**
The LLM never sees raw data. It sees only compact metadata (semantic roles, statistics, correlations) and makes routing and strategy decisions. This is the right division of labour — LLMs are good at reasoning about structure, not at computing statistics.

**Deterministic fallback at every stage**
Every LLM call has a rule-based fallback that produces a complete valid decision without any LLM involvement. The pipeline always completes even under API failures, token limit errors, or malformed LLM responses — and failures are isolated per-stage, so a failure in one call never discards results already produced by another.

**Generalizable across domains and across prompts**
The profiler's `semantic_roles` system abstracts column names into functional roles (measure, dimension, datetime, identifier). Everything downstream reads from roles, not from column names. The same codebase handles sales data, HR data, operations data, student performance data, and e-commerce data without any modification — and the dataset-understanding stage re-scopes relevant columns per question, so the same uploaded file can answer multiple, differently-focused prompts.

**Reusable across a session**
Caching means a second question about an already-uploaded dataset skips re-profiling and re-cleaning entirely.

### Cons

**Four sequential LLM API round trips per new question**
Each run makes up to 4 LLM calls in sequence (fewer when the dataset is cached).

**Free-tier LLM constraints are real constraints**
Token and rate limits on free-tier providers are tight enough that they show up in practice, not just in theory — see the Round 2 problems above.

**Basic pipeline**
This is a general-purpose analytics pipeline and is not tuned for very large or highly complex datasets. It would need further work to scale well beyond what free-tier compute and free-tier LLM budgets comfortably support.

---

## How can AutoInsight beat a raw LLM if we attach a dataset and a prompt

Asking ChatGPT/Claude/Gemini to analyze a 20,000-row CSV directly has fundamental limitations that AutoInsight addresses:

| Capability | Raw LLM | AutoInsight |
|---|---|---|
| Dataset size | ~10,000 rows max (context limit) | No practical limit |
| Statistical accuracy | Hallucinates numbers | Exact — computed by pandas |
| Correlation analysis | Estimates or guesses | Pearson coefficients from the full dataset |
| Outlier detection | Not possible | IQR-based + IsolationForest on full data |
| Count vs sum confusion | Common failure | Prevented by explicit categorical_aggregates with labeled fields |
| Interactive charts | Not available | Plotly HTML charts, cardinality-validated before rendering |
| Reproducibility | Different answer each time | Deterministic analytics layer |
| Auditability | No trace | Full prompt + response log for every LLM call |
| Domain adaptability | Requires re-prompting | Automatic via semantic_roles profiler + per-prompt dataset understanding |
| ML tasks | Cannot run code | KMeans, IsolationForest, RandomForest on real data |
| Multi-question sessions | Re-uploads/re-pastes data each time | Upload once, ask many questions, cached in between |

The key insight is that LLMs are excellent at reasoning about *structure and meaning* but unreliable at computing *exact statistics* on large datasets. AutoInsight uses the LLM for what it does well (interpreting results, writing business narratives, routing decisions) and uses deterministic Python code for what it does well (computing exact statistics on any dataset size). The combination produces results more accurate and more trustworthy than either approach alone.
