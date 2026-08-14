# AutoInsight

## Live Demo

**[Try AutoInsight Live](https://autoinsight-a-data-analytics-agent.onrender.com)**

Link : **https://autoinsight-a-data-analytics-agent.onrender.com**

Note: I am using render here for deploymemt it will take 2 min to load the project as it gets deactivate due to inactiveness after 15 min.

**AutoInsight** it is an autonomous data analysis pipeline that accepts a raw dataset and a analytics question or prompt, then the system runs a full analysis data profiling, cleaning, analytics, visualization, and insight generation without any manual configuration. It uses an LLM as a decision-maker at each stage to choose the right tools, columns, and analysis path from the available based on the provided dataset and analytics question or prompt it receives.

## What exactly this project does:

Given this command:

```bash
python main.py --file dataset/dataset_name.csv --prompt "a specific prompt or a question related to the insight that you want to know from this dataset"
```

AutoInsight will:

1. Load and validate the dataset
2. Profile every column — types, distributions, correlations, semantic roles
3. Ask an LLM: *"Given this profile and this question, what should happen next?"*
4. Clean the data based on the LLM's decision (or a deterministic fallback)
5. Run fixed and variable analytics — summaries, correlations, trends, category comparisons
6. Generate interactive HTML charts
7. Ask the LLM to write a business-level insight report from the analytics results
8. Save everything to `outputs/`

Due to system compatibility issue and Free tier LLM Usage limit a size limit of 25 mb is put on the dataset used for analysis.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                          main.py (CLI)                               │
└───────────────────────────────┬─────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    graph/workflow.py (LangGraph)                      │
│                                                                       │
│   START → ingestion → profiling → decision ──────────────────────┐  │
│                                       │                           │  │
│                         ┌─────────────▼──────────┐               │  │
│                         │   cleaning (node)       │               │  │
│                         └─────────────┬──────────┘               │  │
│                                       │                           │  │
│                                  decision                         │  │
│                                       │                           │  │
│                         ┌─────────────▼──────────┐               │  │
│                         │   analytics (node)      │               │  │
│                         └─────────────┬──────────┘               │  │
│                                       │                           │  │
│                                  decision                         │  │
│                                       │                           │  │
│                         ┌─────────────▼──────────┐               │  │
│                         │  visualization (node)   │               │  │
│                         └─────────────┬──────────┘               │  │
│                                       │                           │  │
│                                  decision                         │  │
│                                       │                           │  │
│                         ┌─────────────▼──────────┐               │  │
│                         │    insights (node)      │               │  │
│                         └─────────────┬──────────┘               │  │
│                                       │                    stop ◄─┘  │
│                                      END                              │
└─────────────────────────────────────────────────────────────────────┘

Decision node calls:
  ┌────────────────┐     ┌────────────────────┐     ┌──────────────────┐
  │  LLM Provider  │     │  Rule-based         │     │  validators.py   │
  │  (Groq/Gemini/ │────▶│  Fallback           │────▶│  (column safety  │
  │   Ollama)      │     │  decision_node.py   │     │   checks)        │
  └────────────────┘     └────────────────────┘     └──────────────────┘

Data layer:
  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐
  │  profiler.py │  │ cleaning_    │  │ analytics_   │  │ visualization│
  │  (semantic   │  │ node.py      │  │ node.py      │  │ _node.py     │
  │   roles)     │  │              │  │              │  │              │
  └──────────────┘  └──────────────┘  └──────────────┘  └──────────────┘
```

### Core Design

The **profiler** is the only layer that knows anything about the dataset's content. It assigns `semantic_roles` (measure columns, dimension columns, datetime columns, identifier columns) based on column names and data types. Every downstream layer — the decision node, analytics, visualization, insight generation — reads only from `semantic_roles`. No hardcoded column names or domain keywords exist outside the profiler. This makes the system fully generalizable across any tabular dataset.

---

## Pipeline Stages

### 1. Ingestion (`ingestion/loader.py`)

Loads the file into a pandas DataFrame. Supported formats: `.csv`, `.xlsx`, `.xls`, `.json`. Validates file path, size limit (25 MB default), and extension.

### 2. Profiling (`profiling/profiler.py`)

Runs 12 profiling steps in a single pass:

| Step | What it computes |
|---|---|
| Shape | Row/column count, memory usage, column names |
| Column type detection | `numeric`, `categorical`, `datetime`, `id_like`, `text`, `boolean` |
| Missing value profiling | Count and % missing per column |
| Duplicate profiling | Exact duplicate rows |
| Cardinality profiling | Low/high cardinality flags |
| Numeric statistical profiling | Mean, median, std, min, max, Q1, Q3, skewness, outlier % |
| Categorical profiling | Top-N value counts, dominant value % |
| Datetime profiling | Date range, valid date % |
| Outlier profiling | IQR-based outlier detection per numeric column |
| Relationship profiling | Pearson correlations, top-8 pairs |
| Prompt relevance profiling | Which columns match terms in the user prompt |
| Aggregation previews | Monthly trend preview + top-category preview (in a single pass — no second profiling round) |

The profiler also assigns `semantic_roles`:

- **measure_columns**: numeric columns that are not identifiers, sorted by keyword priority (e.g. `sales`, `profit`, `amount` rank higher)
- **dimension_columns**: low-cardinality categorical columns, sorted by dimension keywords (e.g. `region`, `category`, `segment`)
- **datetime_columns**: parsed date/time columns
- **identifier_columns**: ID-like columns excluded from all analysis

A quality score (0–100) is computed from missing values, duplicate ratio, type coverage, and outlier presence.

### 3. Decision Node (`decision/decision_node.py`)

The central controller. Called after every stage. Sends a compact profile summary and previous stage reports to the LLM, receives a `DecisionReport` (Pydantic schema), and determines what happens next.

Legal routing per stage:

| Current stage | Legal next nodes |
|---|---|
| profiling | cleaning, stop |
| cleaning | analytics, stop |
| analytics | visualization, stop |
| visualization | insights, stop |

If the LLM call fails or returns invalid JSON, a deterministic rule-based fallback fires. The fallback reads `semantic_roles` directly and builds a sensible strategy without any LLM.

### 4. Cleaning (`cleaning/cleaning_node.py`)

Two layers:

- **Fixed cleaning** (always runs): remove empty rows/columns, normalize column names, drop exact duplicates, basic type correction, missing value report
- **Variable cleaning** (driven by decision): handle missing values, handle outliers (flag, not delete), create datetime features, standardize categories

### 5. Analytics (`analytics/analytics_node.py`)

Two layers:

- **Fixed analytics** (always runs): dataset summary, numeric describe(), categorical entry counts, **categorical aggregates** (count/sum/mean per dimension×measure pair), distribution analysis (skewness/kurtosis), correlation matrix, prompt-focused column list
- **Variable analytics** (driven by decision): category comparison, time trend, correlation analysis
- **ML tasks** (driven by goal): anomaly detection (IsolationForest), clustering (KMeans), regression prediction (RandomForest) — only when the goal and dataset size qualify

### 6. Visualization (`visualization/visualization_node.py`)

Generates interactive Plotly HTML charts. Supported types: `histogram`, `boxplot`, `bar_chart`, `line_chart`, `scatterplot`, `heatmap`, `pie_chart`, `area_chart`, `pairplot`, `missing_value_chart`. Charts are saved to `outputs/charts/`.

### 7. Insights (`insights/insight_node.py`)

Sends a token-optimized prompt to the LLM containing compact versions of the profile, analytics, categorical aggregates, and chart summary. The LLM writes a structured JSON insight report with: executive summary, key findings, data quality notes, visualization explanations, ML findings, limitations, and recommended next questions. Falls back to a deterministic summary if the LLM call fails.

---

## The Decision Node — Controller Design

The decision node is the most important architectural component. It acts as a **stateful controller** that governs the entire pipeline flow.

At each stage it receives:

```json
{
  "user_prompt": "...",
  "current_stage": "cleaning",
  "compact_profile": { "semantic_roles": {...}, "shape": {...}, ... },
  "previous_reports": {
    "cleaning_summary": {...},
    "analytics_summary": {...},
    "visualization_summary": {...}
  },
  "legal_next_nodes": ["analytics", "stop"]
}
```

And returns a `DecisionReport`:

```json
{
  "prompt_answerable": true,
  "system_can_handle": true,
  "dataset_domain": "operations",
  "analysis_goal": "comparison",
  "next_node": "analytics",
  "cleaning_strategy": [...],
  "analytics_strategy": [...],
  "visualization_strategy": [...],
  "reasoning_summary": "..."
}
```

---

## LLM Usage and Prompt Design

AutoInsight uses the LLM in two distinct roles:

### Role 1: Decision maker (called 4× per run)

The decision prompt is built to be:

- **Stage-aware**: the prompt explicitly states which `next_node` values are legal at the current stage — the LLM cannot route backwards
- **Token-efficient**: after the first profiling decision, `deeper_profile` is stripped from the compact profile to avoid resending ~200 tokens of preview data that is already known to the pipeline
- **Schema-safe**: the JSON example in the prompt uses real column names and single concrete values, not pipe-separated placeholders

### Role 2: Insight writer (called 1× per run)

The insight prompt uses:

- `compact_analytics_for_llm()` — strips monthly trend arrays to start/end/peak/trough, keeps only top-3 rows from categorical aggregates, drops kurtosis, limits correlation pairs to 6
- `categorical_aggregates` — passes `count`, `sum`, and `mean` per dimension×metric pair with a neutral note; the LLM is instructed to use `mean` for rate metrics and `sum` for additive metrics
- No domain-specific rules — the LLM infers the correct aggregation from `semantic_roles` in the profile

---

## LLM Used or can be used (Free tier)

| Provider | Config key | Default model |
|---|---|---|
| Groq | `groq` | `llama-3.3-70b-versatile` |
| Google Gemini | `gemini` | `gemini-2.5-flash-lite` |
| Ollama Cloud | `ollama_cloud` | `gpt-oss:120b` |

---

**Required environment variables** (set in `.env` or shell):

```bash
GROQ_API_KEY=your_groq_key
GEMINI_API_KEY=your_gemini_key      # if using Gemini
OLLAMA_API_KEY=your_ollama_key      # if using Ollama Cloud
```

**Python version**: 3.11+

**Key dependencies**: `pandas`, `numpy`, `scikit-learn`, `plotly`, `langgraph`, `pydantic`, `groq`, `google-genai`, `ollama`, `openpyxl`, `xlrd`

---

## Output Structure

```
outputs/
  charts/
    01_bar-chart.html
    02_histogram.html
    03_boxplot.html
    ...
  reports/
    latest_report.json

logs/
  run_2026_07_05_151207.log    ← full run log with all LLM prompts and responses
```

The log file contains complete `[PROMPT START]` / `[PROMPT END]` and `[RESPONSE START]` / `[RESPONSE END]` blocks for every LLM call, making it trivial to debug what the LLM received and what it returned.

---

## Test Runs — Four Datasets

The system was tested on four public Kaggle datasets covering very different domains. Here is a detailed analysis of each run.

---

### Run 1 — AI Impact on Jobs
**Dataset**: [AI Impact on Jobs and Layoff Risk](https://www.kaggle.com/datasets/shivasingh4945/ai-impact-on-jobs-and-layoff-risk-dataset)
**Command**: `python main.py --file dataset\ai_impact.csv --prompt "Which industries are most affected by AI-driven automation?"`
**Log**: `run_2026_07_04_223942.log`
**Result**: `completed_with_llm_fallback`
**Total time**: ~39 seconds

**What happened:**
- Dataset: 20,000 rows, 16 columns, Quality Score 100/100, zero missing values
- Profiling completed in 1 second. The profile correctly identified `industry`, `job_role`, `layoff_risk` as dimension columns and `tasks_automated_percentage`, `routine_task_percentage`, etc. as measure columns
- **Decision 1 (profiling stage)**: The LLM correctly identified the domain as `operations` and goal as `correlation`. It returned a valid response conceptually — but it formatted `cleaning_strategy` as a plain string `["handle_outliers"]` instead of a list of `CleaningAction` objects. Pydantic rejected this with a validation error and the fallback fired. This is the same **Schema format bug** described in the development issues below
- **Decision 2 (cleaning stage)**: LLM succeeded. Correctly chose `category_comparison` on `[industry, tasks_automated_percentage]` with a bar chart — exactly the right strategy for this prompt
- **Decision 3 (analytics stage)**: LLM succeeded. Routed to `visualization`
- **Decision 4 (visualization stage)**: LLM succeeded. Routed to `insights`
- **Insight generation**: Succeeded. The LLM correctly used `mean` (not `sum`) for `tasks_automated_percentage` since it is a percentage rate, not an additive metric — demonstrating that the sum/mean reasoning rule in the prompt is working
- **Insight quality**: Good. Found that Manufacturing (37.97% mean) and Finance (37.53% mean) lead in automation rate. Correctly distinguished that Telecom had the highest absolute sum (95,038) but that mean is more appropriate for comparing rates across industries with different sample sizes. Recommended follow-ups were relevant and actionable

---

### Run 2 — iPhone Resale Prices
**Dataset**: [E-Commerce iPhone Resale and Market Intelligence](https://www.kaggle.com/datasets/jahnavikachhia23/e-commerce-iphone-resale-and-market-intelligence)
**Command**: `python main.py --file dataset\Iphone_sale.csv --prompt "Compare resale prices across US states using the us_state column"`
**Log**: `run_2026_07_04_225502.log`
**Result**: `completed_with_llm_fallback`
**Total time**: ~43 seconds

**What happened:**
- Dataset: 2,371 rows, 16 columns, Quality Score 82/100 (some columns had high missing rates)
- **Decision 1 (profiling stage)**: LLM correctly identified `sales` domain and `comparison` goal. Correctly named `us_state` and `price` as the relevant columns. However it again returned `cleaning_strategy` as a plain string `["handle_missing_values"]` instead of a `CleaningAction` object, triggering the fallback. The fallback correctly advanced to cleaning
- **Decision 2 (cleaning stage)**: LLM succeeded. Chose `category_comparison` on `[us_state, price]` with a bar chart — precisely what the prompt asked for
- **Decisions 3 and 4**: Both succeeded cleanly. Correct routing
- **Insight generation**: Succeeded. Found California ($612.82 mean, $180,169 total), Texas ($281.63 mean, $188,690 total), New Jersey ($484.10 mean). Correctly flagged the data quality issue (some columns >90% missing). The insight correctly used both mean and sum for comparison — California leads by average price, Texas leads by total volume
- **Insight quality**: Strong. The LLM correctly navigated the count/sum/mean distinction without confusion and produced business-relevant findings. The executive summary was slightly contradictory (claimed CA has highest avg price but then said TX has lowest among "top 3" — accurate but confusingly phrased)

---

### Run 3 — Apple Global iPhone Sales
**Dataset**: [Apple Global Product Sales Dataset](https://www.kaggle.com/datasets/ashyou09/apple-global-product-sales-dataset)
**Command**: `python main.py --file dataset\apple_global_sales_dataset.csv --prompt "Find me top 10 cities of Iphone Sales"`
**Log**: `run_2026_07_05_151207.log`
**Result**: `completed` ← **Fully Successfull Run with No Fallback**
**Total time**: ~78 seconds

**What happened:**
- Dataset: 11,500 rows, 27 columns, Quality Score 90/100
- This is the only run where **all four decision LLM calls succeeded** and no fallback fired
- **Decision 1 (profiling stage)**: LLM correctly identified `sales` domain and `comparison` goal. Correctly named `city` and `revenue_usd` as the target columns. Cleaning strategy was correctly formatted as a `CleaningAction` object with `columns` array — no validation error
- **Decision 2 (cleaning stage)**: Succeeded. Maintained focus on `city` × `revenue_usd` comparison
- **Decisions 3 and 4**: Both succeeded
- **Insight generation**: Succeeded. Top 3 cities: Singapore ($394,299 total, $1,663 avg), Hamilton ($130,693 total, $2,562 avg), Kowloon ($127,254 total, $3,635 avg). Correctly used `sum` (additive revenue metric). Kowloon has the highest per-unit revenue despite lower total volume — a non-obvious finding the LLM picked up from the mean vs sum distinction
- **Insight quality**: The prompt asked for top 10 cities but the insight only reported top 3. This is a known limitation — the analytics summary passes only top-3 rows from `categorical_aggregates` and top-5 from variable analytics for token safety. The LLM cannot report what it wasn't given. The insight correctly flagged this as a limitation

---

### Run 4 — Student Performance
**Dataset**: [Student Performance Analytics Dataset](https://www.kaggle.com/datasets/borovai0/student-performance-analytics-dataset)
**Command**: `python main.py --file dataset\student_performance_data.csv --prompt "What factors influenced Students performance most"`
**Log**: `run_2026_07_05_232207.log`
**Result**: `completed_with_llm_fallback`
**Total time**: ~28 seconds

**What happened:**
- Dataset: Quality Score 100/100, zero missing values
- **Decision 1 (profiling stage)**: LLM decision failed with `'dict' object has no attribute 'columns'` — the Bug 1 residual. Despite the fixes, this error is still appearing in one code path that was not yet updated in the running codebase at the time of this test (see development issues)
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
Every LLM call has a rule-based fallback that produces a complete valid decision without any LLM involvement. The pipeline always completes even under API failures, token limit errors, or malformed LLM responses.

**Generalizable across domains**
The profiler's `semantic_roles` system abstracts column names into functional roles (measure, dimension, datetime, identifier). Everything downstream reads from roles, not from column names. The same codebase handles sales data, HR data, operations data, student performance data, and e-commerce data without any modification.

### Cons

**One LLM call per stage = ~4 sequential API round trips**
Each run makes 4–5 LLM calls in sequence.

**Basic Pipeline**
This is the basic analytics pipeline and cannot be used or will not perform well on complex and large datasets. Need to make it more advance.

---

## How can AutoInsight Beat a Raw LLM if we attached a  dataset and a prompt

Asking ChatGPT/Claude/Gemini to analyze a 20,000-row CSV directly has fundamental limitations that AutoInsight addresses:

| Capability | Raw LLM | AutoInsight |
|---|---|---|
| Dataset size | ~10,000 rows max (context limit) | No practical limit |
| Statistical accuracy | Hallucinates numbers | Exact — computed by pandas |
| Correlation analysis | Estimates or guesses | Pearson coefficients from the full dataset |
| Outlier detection | Not possible | IQR-based + IsolationForest on full data |
| Count vs sum confusion | Common failure | Prevented by explicit categorical_aggregates with labeled fields |
| Interactive charts | Not available | Plotly HTML charts |
| Reproducibility | Different answer each time | Deterministic analytics layer |
| Auditability | No trace | Full prompt + response log for every LLM call |
| Domain adaptability | Requires re-prompting | Automatic via semantic_roles profiler |
| ML tasks | Cannot run code | KMeans, IsolationForest, RandomForest on real data |

The key insight is that LLMs are excellent at reasoning about *structure and meaning* but unreliable at computing *exact statistics* on large datasets. AutoInsight uses the LLM for what it does well (interpreting results, writing business narratives, routing decisions) and uses deterministic Python code for what it does well (computing exact statistics on any dataset size). The combination produces results more accurate and more trustworthy than either approach alone.
