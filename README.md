# IntelliRoute

Quality-aware LLM routing  for cost-optimized AI inference. V Semester Mini Project (BCI586), RNSIT CSE (AI & ML).

## Features (all 14, plus Phase-I budget alerts)

| # | Feature | Where |
|---|---------|-------|
| 1 | Prompt input | `frontend/src/pages/HomePage.tsx` |
| 2 | Text or voice input, multilingual. A mic button inside the prompt box records speech; Sarvam speech-to-text (`saaras:v4`) puts the transcript in the box for editing | `frontend/src/components/PromptBox.tsx`, `services/sarvam.py` |
| 3 | Non-English prompts are detected and translated to English before analysis | `intelliroute/services/language.py` |
| 4 | Answers are translated into the chosen response language (default: same as the prompt) | `intelliroute/services/inference.py` |
| 5 | Classification as Low / Medium / High complexity (BGE-small sentence embeddings + structural features + MLP, cost-sensitive decision) | `intelliroute/classifier/` |
| 6 | Model selection by score, showing the routed model and every candidate's score | `intelliroute/routing/router.py` |
| 7 | User can change the routed model before sending | `frontend/src/pages/AnalysisPage.tsx` |
| 8 | Send: call the model (OpenAI / Gemini / Ollama), with retries and automatic fallback on failure | `intelliroute/llm/providers.py`, `services/inference.py` |
| 9 | API key placeholders for Sarvam, OpenAI, Gemini and Ollama | `.env.example` |
| 10 | Feedback on every answer (satisfied / not satisfied, optional comment), stored in SQLite | `intelliroute/storage/db.py` |
| 11 | If not satisfied: escalate to the next stronger model, or pick any model | `Router.next_model`, `frontend/src/pages/AnswerPage.tsx` |
| 12 | Dashboard: per-request tokens, cost, latency, routing time and feedback, plus cost against the GPT-4o-only baseline | `frontend/src/pages/DashboardPage.tsx`, `services/analytics.py` |
| 13 | Optimise for: Balanced, Lowest cost, Best quality, Fastest, Token saver. Changing it after analysis re-routes the prompt immediately | `routing/router.py` (`PREFERENCE_WEIGHTS`), `POST /prompts/{id}/route` |
| 14 | Searchable history, plus a response cache (exact and semantic) | `frontend/src/pages/HistoryPage.tsx`, `services/cache.py` |
| – | Monthly budget with an alert at 80%; at 100% paid models are disabled | `services/analytics.py`, `Router.availability` |

### Routing preferences (feature 13)

| Preference | Weights (quality / cost / latency) | Quality bar | Extra |
|---|---|---|---|
| Balanced | 0.5 / 0.3 / 0.2 | 0.75 | |
| Lowest cost | 0.3 / 0.6 / 0.1 | 0.75 | |
| Best quality | 1.0 / 0 / 0 | 0.85 | Strongest model for the complexity |
| Fastest response | 0.3 / 0.1 / 0.6 | 0.75 | |
| Fewest tokens | 0.3 / 0.6 / 0.1 | 0.75 | Asks the model for a concise answer; output cap 256 / 768 / 1536 tokens |

### Response cache (feature 14)

Before routing, each prompt is checked against earlier answers.

**Two ways to match:**
1. **Exact:** the same normalised English text.
2. **Semantic:** cosine similarity of 0.97 or more between the prompts' sentence embeddings. The classifier has already computed the embedding, so the lookup takes under 1 ms.

**Safeguards:**
- Both prompts must contain the same numbers: "15 + 27" never reuses "15 + 28".
- Answers marked *not satisfied* are never reused.
- Only answers younger than `CACHE_TTL_HOURS` are reused.
- The UI offers the cached answer next to the model routing, and the user decides whether to use it. A cached answer costs $0 and is logged like any other.

**Why 0.97:**

| Prompt pair | Similarity |
|---|---|
| "TCP vs UDP" and "difference between TCP and UDP" | 0.978 (cache hit) |
| "reverse a string in Python" and the same in Java | 0.959 (must not hit) |
| "capital of France" and "capital of Germany" | 0.795 |

### Dashboard (feature 12)

**Headline numbers:**
- Spend vs the GPT-4o-only baseline, and the cost saving
- Satisfaction rate
- Average and p95 model latency
- Routing decision time (target under 300 ms)
- Tokens in and out
- Cache hit rate
- Escalation and fallback counts

**Charts:**
- Cumulative cost, IntelliRoute vs GPT-4o only
- Prompts by complexity
- Calls, latency, feedback and tokens per model

**Table:** every request (prompt, complexity, preference, recommended vs actual model, tokens, cost, baseline cost, latency, feedback, errors), with CSV download.

**How the saving is calculated:** for each answered prompt, baseline = GPT-4o price × the tokens of its first answer. Actual = everything IntelliRoute spent on that prompt, including escalations and fallbacks.

### Pipeline

```
text / voice ─► speech-to-text (voice only) ─► preprocess ─► detect language
            ─► translate to English (if needed) ─► complexity classifier
            ─► router: score each available model ─► user confirms or changes the model ─► Send
            ─► model answer (fallback on failure) ─► translate to response language
            ─► feedback ─► if not satisfied: escalate / choose another model
```

## Model routing

| Model | Provider | List price per 1M tokens (input / output) | Expected quality (low / med / high) |
|-------|----------|----------------------------|------------------|
| Llama 3.2 3B | Ollama (local) | free | 0.80 / 0.55 / 0.30 |
| Gemini 3.5 Flash-Lite | Google | $0.30 / $2.50 | 0.90 / 0.80 / 0.62 |
| GPT-4o-mini | OpenAI | $0.15 / $0.60 | 0.90 / 0.82 / 0.62 |
| GPT-4o | OpenAI | $2.50 / $10.00 | 0.93 / 0.90 / 0.85 |

Selection score for each available model:

```
S = w_q · Q  −  w_c · C_n  −  w_l · L / L_max          balanced weights: 0.5 / 0.3 / 0.2
C_n = log(1 + C/1µ$) / log(1 + C_max/1µ$)          log scale, because prices differ by orders of magnitude
```

- Only models with expected quality ≥ 0.75 for the prompt's complexity are eligible, and the highest score wins.
- Cost and token counts are estimated before sending (expected answer length: 150 / 500 / 1200 tokens by complexity).
- Latency uses an observed average once a model has answered 3 or more prompts at that complexity.
- The quality and latency figures are **priors set by the team, not measurements**. Recalibrate them from the evaluation results.

**When a model fails:**
- Network errors, timeouts and 5xx responses are retried twice with backoff.
- Out-of-credit, quota and retired-model errors are not retried. The model is marked unavailable for 10 minutes and the request falls back to another model.
- Every attempt is logged, including failed ones.

Each answer also shows what GPT-4o would have cost for the same tokens. GPT-4o is the premium-only baseline from Phase-I.

## Setup (Windows, PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env      # then put your SARVAM_API_KEY (and LLM keys) into .env

cd frontend
npm install                 # needs Node.js 20 or newer
cd ..
```

The trained classifier is committed in `artifacts/`. To retrain it: `.\.venv\Scripts\python scripts\train_classifier.py`.

Without a Sarvam key, English text prompts still work. Voice and non-English prompts need the key.

## Run

Use two terminals, both started in the project root.

```powershell
# 1. Backend (FastAPI) at http://127.0.0.1:8000, API docs at /docs
.\.venv\Scripts\python -m uvicorn intelliroute.api.main:app --reload

# 2. Frontend (React + Vite) at http://127.0.0.1:5180
cd frontend
npm run dev
```

The frontend calls `/api/...`, and the Vite dev server forwards those calls to the backend. If port 8000 is busy, start the backend with `--port 8001` and create `frontend/.env` containing `INTELLIROUTE_API_URL=http://127.0.0.1:8001`.

### Frontend pages

| Page | What it shows |
|---|---|
| Ask (`/`) | Prompt box with mic button, Optimise for, prompt and answer language, examples |
| Analysis (`/analysis`) | Difficulty rating, chosen model and every candidate's score, live Optimise for, saved-answer offer, Send |
| Answer (`/answer`) | Opens after Send, with a Back button. Answer, tokens, cost, time, saving vs GPT-4o, feedback and escalation |
| Dashboard (`/dashboard`) | Savings, tokens, speed, ratings, budget, charts and a CSV export of every request |
| History (`/history`) | Search and filter past prompts and answers; ask one again |
| How it works (`/how-it-works`) | Plain-language guide to the pipeline and the Optimise for options |

## Tests

```powershell
.\.venv\Scripts\python -m pytest -q
```

The Sarvam tests use a mocked HTTP transport, so they need no key and no network.

## API

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/health` | Backend, Sarvam key and classifier status |
| GET | `/languages` | Supported language codes |
| GET | `/classifier/metrics` | Training metrics and model comparison |
| POST | `/analyze/text` | `{"text": "...", "source_language": "auto", "preference": "balanced", "input_mode": "text"}` → language, English text, complexity, routing |
| POST | `/analyze/voice` | multipart `file` (+ optional `language_code`) → transcript plus the same analysis |
| POST | `/transcribe` | multipart `file` (+ optional `language_code`) → transcript only (used by the mic button) |
| POST | `/prompts/{id}/route` | `{"preference": "quality"}` → re-score an analysed prompt for a new preference |
| POST | `/translate` | `{"text": "...", "target_language": "kn-IN"}` → English text translated to the target |
| GET | `/models` | Model registry with prices, quality priors and availability |
| POST | `/generate` | `{"prompt_id": 1, "model_id": "gpt-4o-mini", "response_language": "kn-IN"}` → answer, tokens, cost, latency |
| POST | `/responses/{id}/feedback` | `{"satisfied": false, "comment": "..."}` → next model to escalate to, plus alternatives |
| GET | `/prompts/{id}` | A prompt with all its answers and feedback |
| POST | `/cache/use` | `{"prompt_id": 7, "source_response_id": 3, "similarity": 0.98}` → serve the cached answer |
| GET | `/analytics` | Dashboard data: summary, per-model stats, cost timeline, all requests |
| GET | `/budget` | This month's spend against `BUDGET_LIMIT_USD` |
| GET | `/history` | `?q=&complexity=&model_id=&feedback=&limit=` → matching prompts with their answers |

## Complexity classifier

### How it works

```
prompt (English) ─► BGE-small transformer ─► 384-d sentence embedding ─┐
                ─► 10 structural features (length, lists, code, maths…) ┴► MLP classifier
                ─► P(low), P(medium), P(high) ─► minimum-expected-cost decision ─► label
```

- **Sentence embedding** (`BAAI/bge-small-en-v1.5`): a pretrained transformer maps each prompt to a vector that captures its meaning. "Build a complete app for 10 lakh customers" lands near "design a scalable platform" even though they share no words.
- **Structural features** describe the shape of a prompt only: length, sentences, lists, numbers, code, maths. There are no keyword lists.
- **Classifier:** a multi-layer perceptron (one hidden layer of 256), chosen by nested cross-validation from 8 candidates.
- **Cost-sensitive decision:** under-classifying a hard prompt hurts answer quality more than over-classifying an easy one costs in money. So the label minimises expected cost under this matrix (rows = true class, columns = predicted):

  |  | low | medium | high |
  |---|---|---|---|
  | **low** | 0 | 1 | 2 |
  | **medium** | 2 | 0 | 1 |
  | **high** | 4 | 2 | 0 |

  A prompt that is 60% medium and 40% high is therefore routed as high.

### Data

| File | Prompts | Role |
|------|---------|------|
| `data/training/*.csv` → `data/training_prompts.csv` | 479 (162 / 165 / 152) | Training and cross-validation |
| `data/complexity_dataset.csv` | 225 | Test set A: hand-written, never used for training or model selection |
| `data/challenge_prompts.csv` | 36 | Test set B: hard cases (short-but-hard, long-but-easy, Indian English). Never trained on |

`scripts/build_training_set.py` merges the training files. It removes near-duplicates, and removes any training prompt too similar to a test prompt (Jaccard ≥ 0.8), so the test sets don't leak into training. Labelling rules are in [data/LABELING_RUBRIC.md](data/LABELING_RUBRIC.md).

### Results

`scripts/train_classifier.py` runs nested cross-validation: an inner 3-fold grid search tunes hyper-parameters, and the outer stratified 5-fold split scores the tuned model. It selects by outer macro-F1. Accuracy below uses the cost-sensitive decision rule.

| Model | CV macro-F1 | Test A accuracy | Test B accuracy |
|-------|-------------|-----------------|-----------------|
| TF-IDF + Logistic Regression (baseline) | 0.923 ± 0.024 | 0.916 | 0.944 |
| MiniLM + Logistic Regression | 0.948 ± 0.024 | 0.907 | 0.972 |
| MiniLM + SVM (RBF) | 0.946 ± 0.024 | 0.902 | 0.972 |
| MiniLM + MLP | 0.959 ± 0.027 | 0.924 | 0.972 |
| BGE-small + Logistic Regression | 0.967 ± 0.015 | 0.929 | 0.972 |
| BGE-small + SVM (RBF) | 0.946 ± 0.023 | 0.924 | 0.972 |
| **BGE-small + MLP (selected)** | **0.973 ± 0.011** | **0.947** | 0.944 |
| MiniLM + LR without structural features (ablation) | 0.921 ± 0.021 | 0.898 | 0.944 |

- **Deployed model:** refit on the training set plus test set A, then scored on test set B, which it has never seen: 0.972 (35 of 36).
- **Speed:** one classification takes about 25–30 ms on CPU (the target is under 300 ms).

All numbers are written to `artifacts/classifier_metrics.json`, including confusion matrices and under- and over-classification rates for both decision rules.

**Limitations:**
- The training prompts were written to the rubric for the project, not collected from real users.
- Test set B is small (36 prompts).
- Adding real prompts logged by the app (with the team's labels) and retraining is the most valuable next step.

## Language handling

- **Auto-detect:** text in an Indian script goes to Sarvam `text-lid`, with a Unicode-script fallback. Latin text that clearly reads as English skips the API call. Other Latin text, such as romanised Hindi, goes to `text-lid`.
- **Translation:** `mayura:v1` for the 11 languages it covers, otherwise `sarvam-translate:v1` (all 22). Long text is split at sentence boundaries to stay within each model's character limit.
- **Retries:** Sarvam calls time out after 30 s and retry twice with exponential backoff on timeouts, network errors and HTTP 429/5xx.
