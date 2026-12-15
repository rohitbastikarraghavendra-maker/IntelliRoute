# IntelliRoute Master Reference

**IntelliRoute: Quality-Aware LLM Routing for Cost-Optimized AI Inference**

V Semester Mini Project (BCI586), Batch 2 · Department of CSE (AI & ML), RNS Institute of Technology, Bengaluru · Academic year 2026–27

| Team member | USN | Section |
|---|---|---|
| Rohit R Bastikar | 1RN24CI159 | C |
| Nehal Mayoor Divakar | 1RN24CI118 | B |
| N Pooja Karanth | 1RN24CI115 | B |
| Sai Anwesh G S | 1RN24CI163 | C |

**Guide:** Dr. Andhe Pallavi, Professor and HoD · **Review-II:** 16 December 2026, 3:00 PM · **Prepared:** 15 December 2026, from the code in the project folder on that date

## Contents

- [0. Read this first](#0-read-this-first)
- [1. Project overview](#1-project-overview)
- [2. Literature survey and research gap](#2-literature-survey-and-research-gap)
- [3. Objectives and results](#3-objectives-and-results)
- [4. System architecture](#4-system-architecture)
- [5. End-to-end workflow](#5-end-to-end-workflow)
- [6. Algorithms](#6-algorithms)
- [7. Technology stack](#7-technology-stack)
- [8. Diagrams](#8-diagrams)
- [9. Use cases and examples](#9-use-cases-and-examples)
- [10. Implementation guide and code screenshots](#10-implementation-guide-and-code-screenshots)
- [11. Prompts](#11-prompts)
- [12. Testing and results](#12-testing-and-results)
- [13. Cost and token pricing](#13-cost-and-token-pricing)
- [14. Screenshots, reproduction and deployment](#14-screenshots-reproduction-and-deployment)
- [15. Similar projects](#15-similar-projects)
- [16. AI tools, SDGs and programme outcomes](#16-ai-tools-sdgs-and-programme-outcomes)
- [17. Missing evidence and inconsistencies](#17-missing-evidence-and-inconsistencies)
- [18. Conclusion and future scope](#18-conclusion-and-future-scope)
- [19. Viva questions](#19-viva-questions)
- [20. References](#20-references)
- [Appendix: source files for this document](#appendix-source-files-for-this-document)

## 0. Read this first

### 0.1 Evidence labels

Every claim in this document carries one of these labels where it matters. Keep the labels when you copy a number into the report or PPT.

| Label | Meaning |
|---|---|
| [IMPLEMENTED] | In the code today. A file path is given. |
| [MEASURED] | Produced by running something: the tests, the training script, or the app's own request log. |
| [ESTIMATED] | Calculated from list prices and assumed answer lengths. No model was called. |
| [PRIOR] | A value the code assumes. It was chosen, not measured. |
| [PROPOSED] | Planned in Phase-I or suggested here. Not in the code. |

### 0.2 Eight things everyone must know before presenting

1. **The 77.9% saving on the dashboard is not our headline result.** GPT-4o has never answered a request because the OpenAI account has no credits. Hard prompts fell back to the cheaper Gemini model, which makes the saving look larger than it would be. See [section 13](#13-cost-and-token-pricing).
2. **With every model online, the estimated saving is 29% (Balanced) to 34% (Lowest cost) on an even mix of easy, medium and hard prompts.** This is below our 40% target. It reaches 49–57% when half the prompts are easy and only 15% are hard.
3. **We have not measured answer quality.** The quality figures (0.80, 0.55 and so on) are assumptions in the code. The 90% quality-retention objective is untested.
4. **There is no automatic quality judge.** Escalation starts when the *user* clicks "Not satisfied". The GPT-4o-mini judge from Phase-I is [PROPOSED].
5. **The datasets were written by an AI assistant, not by the team and not by real users.** The README says "hand-written". Say this openly if asked. See [section 12.2](#122-datasets-and-where-they-came-from).
6. **The first routing decision after about 15 idle seconds takes about 2 seconds on this laptop**, which misses our 300 ms target. A one-line setting fixes it without changing code. See [section 12.7](#127-routing-decision-time).
7. **Routing changes as the app learns real speeds.** Llama is slow on this laptop (about 21 s on average), so Balanced now sends easy prompts to GPT-4o-mini instead of Llama. Start from a fresh database for the demo. See [section 14.2](#142-set-up-a-clean-demo).
8. **Voice and translation have never been run against the real Sarvam service**, because no Sarvam key has been added. They are tested with simulated replies only.

### 0.3 Which sections each task needs

| Task | Main sections | Also useful |
|---|---|---|
| 1. Academic report | 1–7, 12, 13, 18, 20 | 16, 17 |
| 2. Review-II PPT | 0.2, 1, 3, 4, 6.1, 12.4, 13, 18 | 19 |
| 3. Diagrams, use cases, prompt history | 8, 9, 11 | `diagrams/` folder |
| 4. Code screenshots, testing, deployment, cost | 10, 12, 13, 14 | `evidence/` folder |

The circular lists six evaluation criteria: abstract; topic, problem and objectives; breadth of literature survey; methodology and implementation; results, inferences and outcomes; documentation. All four members must present, and a working demonstration is required. The signed report must reach the guide. The project brief asks for at least 30 IEEE references in the group report and 15 in each individual report.

## 1. Project overview

### 1.1 Abstract

Most applications built on Large Language Models (LLMs) send every prompt to one fixed model, so a simple definition is billed at the same rate as a system-design task. IntelliRoute is a router that sits between the user and several models. It classifies each prompt as Low, Medium or High complexity, scores every available model on expected quality, estimated cost and expected delay, and recommends the best one. The user can accept or change the choice, rate the answer, and move up to a stronger model.

The classifier combines BGE-small sentence embeddings with ten structural features in a multi-layer perceptron, and applies a cost-sensitive decision rule. It reached 97.3% macro-F1 in nested cross-validation and 94.7% accuracy on 225 held-out prompts. The router works across one local model (Llama 3.2 3B) and three cloud models (Gemini 3.5 Flash-Lite, GPT-4o-mini, GPT-4o), with automatic fallback, response caching, budget control, an analytics dashboard, and voice and Indian-language input. On an even mix of prompts, the estimated cost is 29–34% lower than sending everything to GPT-4o, and the saving grows as the share of easy prompts grows. A measured comparison of answer quality is future work.

### 1.2 Problem statement

From the approved Phase-I report:

> Development of an Intelligent, Quality-Aware Routing System for Dynamically Selecting the Most Suitable Large Language Model (LLM) Based on User Prompt Complexity, Task Requirements, and Expected Response Quality, While Optimizing API Usage Costs, Reducing Inference Latency, and Ensuring Reliable AI-Generated Responses.

In plain words: **send each prompt to the cheapest model that can still answer it well, and make it easy to move up when the answer falls short.**

### 1.3 Why the problem matters

- **Price gap.** GPT-4o costs $2.50 per million input tokens and $10.00 per million output tokens. GPT-4o-mini costs $0.15 and $0.60, which is about 16.7 times less. A local Llama model has no API charge.
- **Small models alone are not enough.** They struggle with design, proofs and long multi-step work.
- **One provider is a single point of failure.** We saw this ourselves: every OpenAI call failed because the account had no credits, and the app kept answering through Gemini.

### 1.4 What we built

| Area | What exists today |
|---|---|
| Input | Text, or speech through a microphone button; English and 22 Indian languages |
| Understanding | Learned Low / Medium / High classifier with probabilities |
| Routing | Scored choice among 4 models, 5 "Optimise for" settings, visible reasons, manual override |
| Reliability | Retries, automatic fallback, temporary blocking of failing models |
| Quality control | User rating, one-click move to the next stronger model |
| Cost control | Token and cost log, monthly budget with alert, response cache |
| Visibility | Dashboard, searchable history, "How it works" page |

## 2. Literature survey and research gap

### 2.1 Key papers

| Work | Approach | Reported result | What it leaves open for us |
|---|---|---|---|
| FrugalGPT, Chen et al. [1] | Prompt adaptation, cache, cascade with a learned answer scorer | Up to 98% lower cost while matching GPT-4 on the authors' tasks | Scorer is trained per task; cloud APIs only |
| Hybrid LLM, Ding et al. [2] | Router predicts the quality gap between a small and a large model | Up to 40% fewer large-model calls with no quality drop | Two models only; no check after the answer |
| AutoMix, Aggarwal et al. [3] | Small model answers and checks itself; a router escalates | Over 50% lower compute cost at comparable performance | Extra verification calls add delay |
| RouteLLM, Ong et al. [4] | Routers trained on human preference data | More than 2× lower cost without losing quality | Choice between one strong and one weak model |
| OptiRoute, Piskala et al. [5] | Task analysis, kNN search, user priorities | Selects by cost, speed, accuracy or ethics | Needs a pre-evaluated model store |
| Routing surveys [6], [7] | Taxonomies of routing and cascading | Deciding before generation avoids paying for wasted answers | No single working system |
| RouterBench, Hu et al. [13] | Benchmark for multi-model routers | Standard way to compare routers | We have not run it |
| Routing and cascading, Dekoninck et al. [16] | One theory covering both approaches | Combining both can beat either | Supports our "route first, escalate later" design |
| GPTCache [21], GPT Semantic Cache [22] | Reuse answers for similar questions | Fewer model calls | Risk of returning a wrong near-match, which our number check reduces |

Results are as reported by each paper. We have not reproduced them.

### 2.2 Gaps from Phase-I and what we did

| Gap | FrugalGPT | Hybrid LLM | AutoMix | RouteLLM | OptiRoute | IntelliRoute today |
|---|---|---|---|---|---|---|
| G1 Three or more local and cloud models | partly | no | partly | no | yes | **Yes** [IMPLEMENTED] |
| G2 Answer check and escalation | yes | no | yes | no | partly | **Partly**: the user judges the answer; no automatic check |
| G3 Retry and fallback on failure | no | no | no | no | partly | **Yes** [IMPLEMENTED] |
| G4 Live cost tracking and budget limit | partly | no | no | no | partly | **Yes** [IMPLEMENTED] |
| G5 Cache for repeated prompts | yes | no | no | no | no | **Yes**, exact and semantic [IMPLEMENTED] |
| G6 User priority for cost, quality or speed | partly | partly | partly | partly | yes | **Yes**, five settings [IMPLEMENTED] |

The ratings for the other papers come from our Phase-I presentation and reflect our reading of each paper's reported method. Phase-I marked G2 as fully covered by our proposal. Change that to "partly" in the Review-II slides unless the judge is built.

### 2.3 Our contributions

Be precise here. None of the individual techniques is new. Our contribution is the combination and the design choices:

1. **One working system** that joins complexity classification, multi-model scoring, fallback, user-driven escalation, caching, budget control and analytics across local and cloud models.
2. **A cost-sensitive routing decision.** Sending a hard prompt to a weak model is penalised more than the reverse, so doubtful prompts go to a stronger class.
3. **Log-scaled cost in the score**, which keeps free, cheap and expensive models distinguishable.
4. **One embedding, two uses.** The vector computed for classification is reused for the semantic cache, so the cache lookup needs no extra model call.
5. **Access in Indian languages** by translating to English before classification.
6. **Open reasoning.** The user sees every candidate's score, why a model was chosen, and which model would have been best if it is offline.

## 3. Objectives and results

### 3.1 Scorecard against Phase-I targets

| Objective | Target | Result today | Status |
|---|---|---|---|
| O1 Classify prompts | ≥ 80% accuracy | 94.7% on 225 held-out prompts; 94.4% on 36 hard cases (97.2% for the deployed model) [MEASURED] | **Met**, with the dataset caveat in 12.2 |
| O2 Reduce API cost | ≥ 40% below GPT-4o only | 29–34% on an even mix; 49–57% on a 50/35/15 mix [ESTIMATED] | **Depends on traffic; not yet measured** |
| O3 Keep answer quality | ≥ 90% of baseline score | No judge and no GPT-4o answers | **Not measured** |
| O4 Recover from failures | ≥ 95% answered | 4 of 5 affected requests recovered automatically [MEASURED]; fallback tests pass | **Not shown**; the sample is too small |
| O5 Fast routing | < 300 ms | 16 of 37 logged decisions under 300 ms; the rest took 2 s or more [MEASURED] | **Not met by default**; cause and fix known |
| O6 Track cost and budget | 100% logged; alert at 80% | Every model call is logged; alert and cut-off work | **Met** for model calls |
| O7 Avoid repeat calls | Zero API cost for repeats | 2 cache hits logged at $0 [MEASURED] | **Met** |
| O8 Respect user priority | 3 modes | 5 modes | **Exceeded** |

### 3.2 Scope changes since Phase-I

| Phase-I plan | What was built | Reason |
|---|---|---|
| TF-IDF with Logistic Regression or Random Forest | BGE-small embeddings with an MLP | The first version used TF-IDF, fixed keyword lists and Logistic Regression. It rated a clearly hard prompt as Medium, and the team asked for a better method |
| Streamlit with Plotly | React, Tailwind and Recharts | The required page flow, styling and in-box microphone were hard to achieve in Streamlit |
| Three models | Four models | Gemini 3.5 Flash-Lite was added as a low-cost cloud option |
| English text only | Voice and 22 Indian languages | Added in the team's feature list |
| GPT-4o-mini judge with a 7/10 threshold | User rating and one-click escalation | Not built |
| Cache checked before classification | Cache checked after classification | The classifier's embedding is reused for the lookup |
| Cached answer returned automatically | Cached answer offered; the user decides | Avoids silently returning a near-match |
| 30 s timeout | 60 s for cloud models, 120 s for Ollama, 30 s for Sarvam | Local models are slow to load and answer |
| About 300 benchmark prompts | 261 labelled prompts for classification only | The answer benchmark needs OpenAI credits |

## 4. System architecture

### 4.1 Five layers

```mermaid
%% name: 01_architecture
flowchart TB
  U(["User: text or voice"])
  subgraph P["1. Presentation: React, port 5180"]
    direction LR
    ASK["Ask"] --- ANA["Analysis"] --- ANS["Answer"] --- DASH["Dashboard"] --- HIST["History"]
  end
  subgraph A["2. Application: FastAPI, port 8001"]
    direction LR
    API["REST API<br/>main.py"] --- PIPE["PromptPipeline"] --- INF["InferenceService"] --- ANL["Analytics"]
  end
  subgraph R["3. Intelligence"]
    direction LR
    LANG["LanguageService"] --- CLS["ComplexityClassifier<br/>BGE + MLP"] --- RT["Router<br/>scoring"] --- CA["ResponseCache"]
  end
  subgraph M["4. Models and external services"]
    direction LR
    OLL["Llama 3.2 3B<br/>Ollama, local"] --- GEM["Gemini 3.5<br/>Flash-Lite"] --- MINI["GPT-4o-mini"] --- G4["GPT-4o"] --- SAR["Sarvam AI<br/>speech, translation"]
  end
  subgraph D["5. Data"]
    direction LR
    DB[("SQLite<br/>prompts, responses")] --- ART[("Trained classifier<br/>and metrics")]
  end
  U --> P
  P -- "/api over HTTP" --> A
  A --> R
  R --> M
  A --> D
```

### 4.2 Modules and how they interact

| Module | Responsibility | Uses |
|---|---|---|
| `intelliroute/api/main.py` | Starts the services, defines the endpoints, turns errors into HTTP codes | Everything below |
| `services/pipeline.py` | Runs the analysis steps in order and times them | preprocess, language, classifier, sarvam |
| `services/preprocess.py` | Cleans the text | – |
| `services/language.py` | Detects language, translates to and from English | sarvam |
| `services/sarvam.py` | Calls the Sarvam API with retries | httpx |
| `classifier/` | Features, embeddings, training, decision rule, prediction | sentence-transformers, scikit-learn |
| `routing/registry.py` | Models, prices, quality and speed assumptions | config |
| `routing/router.py` | Scores models; picks next and fallback models | registry, providers, database speeds |
| `llm/providers.py` | Calls OpenAI, Gemini and Ollama with retries and blocking | httpx |
| `services/inference.py` | Generates answers, falls back, serves cached answers, handles feedback | router, providers, language, db |
| `services/cache.py` | Exact and semantic lookup | db |
| `services/analytics.py` | Dashboard figures and budget status | db |
| `storage/db.py` | SQLite tables, migrations and queries | – |
| `frontend/src/` | The six pages and the browser session state | REST API |

### 4.3 Design decisions worth defending

- **Two calls instead of one.** `/analyze/text` decides and `/generate` spends money. The user sees the choice before paying for it.
- **Models are data, not code.** Adding a model from a supported provider means one entry in `registry.py`.
- **Providers share one interface** (`available` and `generate`), so the router does not know which company it is calling.
- **The browser never sees an API key.** Keys stay in the backend's environment.

## 5. End-to-end workflow

### 5.1 Steps

| # | Step | Where | Logged timing |
|---|---|---|---|
| 1 | User types or dictates a prompt and picks "Optimise for" | `HomePage.tsx`, `PromptBox.tsx` | – |
| 2 | Clean the text; cut at 4,000 characters | `preprocess()` | `preprocess_ms` |
| 3 | Detect the language | `LanguageService.detect()` | `language_detection_ms` |
| 4 | Translate to English if needed | `LanguageService.to_english()` | `translation_ms` |
| 5 | Classify complexity | `ComplexityClassifier.predict()` | `classification_ms` |
| 6 | Score the models | `Router.rank()` | `routing_ms` |
| 7 | Look for a saved answer | `ResponseCache.lookup()` | `cache_lookup_ms` |
| 8 | Save the prompt and the decision | `Database.create_prompt()` | – |
| 9 | Show the analysis; the user may change the setting or the model | `AnalysisPage.tsx` | – |
| 10 | Send; call the model; fall back if it fails | `InferenceService.generate()` | `latency_ms` |
| 11 | Translate the answer if another language was chosen | `LanguageService.from_english()` | `translation_ms` |
| 12 | Save tokens, cost and time; show the answer | `Database.create_response()` | – |
| 13 | User rates it; if not satisfied, offer a stronger model | `InferenceService.feedback()` | – |

### 5.2 Flowchart

#### Part 1: from prompt to decision

```mermaid
%% name: 02a_workflow_analysis
flowchart TD
  S(["Prompt"]) --> V{"Voice?"}
  V -- yes --> STT["Speech to text<br/>user can edit"]
  V -- no --> PRE["Clean text"]
  STT --> PRE
  PRE --> L{"English?"}
  L -- no --> TR["Translate to English"]
  L -- yes --> CL["Classify: Low, Medium or High"]
  TR --> CL
  CL --> RK["Score all available models"]
  RK --> CH{"Saved answer?"}
  CH -- "yes, and user accepts" --> USE(["Show saved answer, $0"])
  CH -- "no, or user declines" --> SEL(["Show chosen model<br/>continue to part 2"])
```

#### Part 2: from Send to a satisfied user

```mermaid
%% name: 02b_workflow_answer
flowchart TD
  SEL(["User confirms or changes the model, clicks Send"]) --> GEN["Call the model"]
  GEN --> OK{"Answered?"}
  OK -- "no, after retries" --> FB{"Another model left?"}
  FB -- "yes: fall back" --> GEN
  FB -- no --> ERR(["Show error"])
  OK -- yes --> OUT["Translate if needed, log, show answer"]
  OUT --> SAT{"Satisfied?"}
  SAT -- yes --> E(["Done"])
  SAT -- "no: user picks a stronger model" --> GEN
```

## 6. Algorithms

### 6.1 Overview

| # | Algorithm | Purpose | Status |
|---|---|---|---|
| A1 | Text cleaning | Same text, same result | [IMPLEMENTED] |
| A2 | Language detection with layered checks | Avoid needless API calls | [IMPLEMENTED] |
| A3 | Translation with sentence-aware chunking | Stay within API limits | [IMPLEMENTED] |
| A4 | Sentence embedding, BGE-small | Capture meaning | [IMPLEMENTED] |
| A5 | Structural features | Capture shape | [IMPLEMENTED] |
| A6 | MLP classifier | Predict complexity | [IMPLEMENTED] |
| A7 | Nested cross-validation and grid search | Choose a model fairly | [IMPLEMENTED] |
| A8 | Minimum expected cost decision | Prefer safe mistakes | [IMPLEMENTED] |
| A9 | Model selection score | Pick the model | [IMPLEMENTED] |
| A10 | Token, cost and delay estimation | Feed the score | [IMPLEMENTED] |
| A11 | Retry, blocking and fallback | Survive failures | [IMPLEMENTED] |
| A12 | Escalation | Improve a poor answer | [IMPLEMENTED], user-triggered |
| A13 | Exact and semantic cache | Reuse answers | [IMPLEMENTED] |
| A14 | Budget control and savings calculation | Control spending | [IMPLEMENTED] |
| A15 | Automatic answer judge | Detect poor answers | [PROPOSED] |

### 6.2 A1 to A3: preparing the prompt

**A1, text cleaning** (`services/preprocess.py`). Applies Unicode NFC normalisation, removes control characters, collapses spaces and extra blank lines, and cuts at 4,000 characters with a warning. NFC matters for Indian scripts, where one visible character can be stored in more than one way.

**A2, language detection** (`services/language.py`).

```text
detect(text, hint):
  if the user chose a language: return it
  script = most frequent Indian script in text (by Unicode range), or none
  if script is none and looks_english(text): return English      # no API call
  if Sarvam key is set: ask Sarvam text-lid; return its answer if supported
  if that fails: return the script's likely language, or English with a warning

looks_english(text):
  if any romanised Indian word (kya, hai, enu, ...): return false
  return share of common English words >= 0.15
         or (text has at most 4 words and contains at least 1 common English word)
```

These word lists are used only for language detection. Complexity classification has no keyword lists.

**A3, translation** (`chunk_text`, `_translate`). Uses `mayura:v1` (11 languages, 1,000 characters per call) when it covers both languages, otherwise `sarvam-translate:v1` (2,000 characters). Long text is split at sentence ends, including the Devanagari danda (।), then joined again.

**Why this way:** the cheap local check handles ordinary English at no cost, and the API is used only when there is real doubt.

### 6.3 A4 and A5: turning a prompt into numbers

**A4, sentence embedding.** `BAAI/bge-small-en-v1.5` [24] is a pretrained transformer that maps text to a 384-number vector of length 1. Prompts with similar meaning get vectors that point in similar directions, even with no shared words. We use it as it is and do not fine-tune it.

**A5, ten structural features** (`classifier/features.py`):

| Feature | Meaning | Feature | Meaning |
|---|---|---|---|
| `log_words` | ln(1 + words) | `avg_word_length` | Mean letters per word |
| `log_chars` | ln(1 + characters) | `numbers` | Count of numbers |
| `sentences` | Sentence count | `list_items` | Numbered or bulleted lines |
| `questions` | Count of "?" | `has_code` | 1 if code-like patterns appear |
| `commas` | Count of "," | `has_math` | 1 if maths-like patterns appear |

The classifier input is `x = [embedding (384), standardised features (10)]`, which is 394 numbers.

**Why both:** the embedding captures meaning and the features capture shape. In our ablation, removing the features from MiniLM + Logistic Regression lowered cross-validated macro-F1 from 0.948 to 0.921 [MEASURED]. We ran that ablation on MiniLM only, not on the deployed BGE model.

### 6.4 A6: the classifier

A multi-layer perceptron with one hidden layer of 256 units (scikit-learn `MLPClassifier`).

```text
h = ReLU(W1·x + b1)                      394 inputs -> 256 hidden units
P = softmax(W2·h + b2)                   256 -> 3 classes: low, medium, high

softmax(z)_k = exp(z_k) / Σ_j exp(z_j)

Loss = −(1/n) Σ_i ln P(y_i | x_i)  +  (α / 2n) · (‖W1‖² + ‖W2‖²)       α = 0.01
Trainable values = (394+1)·256 + (256+1)·3 = 101,891
```

- **Training:** back-propagation [28] with the Adam optimiser (scikit-learn's default), up to 1,000 iterations, random seed 42.
- **Why chosen:** it had the highest cross-validated macro-F1 of eight candidates.
- **Be honest about the margin.** BGE with Logistic Regression scored 0.967 ± 0.015 against 0.973 ± 0.011 for the MLP. The gap is smaller than the variation between folds, so we cannot claim the MLP is clearly better. The choice of BGE over MiniLM matters more.
- **Why not a large LLM as the classifier:** it would add cost and delay to every prompt, which defeats the purpose.

### 6.5 A7: nested cross-validation

```text
for each of 8 candidates:
  for each of 5 outer folds (stratified):
     tune settings on the other 4 folds with a 3-fold grid search (inner loop)
     score the tuned model on the held-out fold
  candidate score = mean macro-F1 over the 5 outer folds
pick the candidate with the best score
then, and only then, report it on test sets A and B
```

**Why:** tuning and scoring on the same data gives scores that are too optimistic [31], [32]. The inner loop tunes and the outer loop scores.

**Macro-F1** is the plain average of the F1 score of the three classes, so each class counts equally:

```text
precision = TP / (TP + FP)     recall = TP / (TP + FN)     F1 = 2·P·R / (P + R)
macro-F1 = (F1_low + F1_medium + F1_high) / 3
```

### 6.6 A8: cost-sensitive decision

Wrong routes are not equally bad. A hard prompt sent to a weak model gives a poor answer. An easy prompt sent to a strong model only costs slightly more. So we choose the label with the lowest expected cost, following cost-sensitive learning [34]:

```text
label = argmin_j  Σ_i  P(i | prompt) · C[i][j]
```

| True level (i) | Predict Low | Predict Medium | Predict High |
|---|---|---|---|
| **Low** | 0 | 1 | 2 |
| **Medium** | 2 | 0 | 1 |
| **High** | 4 | 2 | 0 |

**Worked example.** Suppose P(low) = 0, P(medium) = 0.6, P(high) = 0.4.

- Predict Low: 0.6×2 + 0.4×4 = **2.8**
- Predict Medium: 0.6×0 + 0.4×2 = **0.8**
- Predict High: 0.6×1 + 0.4×0 = **0.6**, the lowest, so the label is **High**

The most probable label was Medium. The rule chose the safer one. The matrix values were chosen by design, not learned [PRIOR].

**Effect on test set A** [MEASURED]: accuracy fell slightly from 95.6% to 94.7%, while hard prompts rated Low fell from 1 to 0. We gave up a little accuracy to remove the worst type of mistake.

### 6.7 A9: model selection score

This is the heart of the project (`Router.rank`, `routing/router.py`).

```text
S(m) = wq · Q(m, c)  −  wc · Cn(m)  −  wl · L(m) / Lmax

Cn(m) = ln(1 + C(m)/ε) / ln(1 + Cmax/ε)          ε = $0.000001
```

| Symbol | Meaning |
|---|---|
| Q(m, c) | Expected quality of model m at complexity c, 0 to 1 [PRIOR] |
| C(m) | Estimated cost of this request on model m |
| L(m) | Expected delay of model m |
| Cmax, Lmax | Largest cost and delay among available models |
| wq, wc, wl | Weights from the "Optimise for" setting |

| Optimise for | wq | wc | wl | Minimum quality | Extra |
|---|---|---|---|---|---|
| Balanced | 0.5 | 0.3 | 0.2 | 0.75 | – |
| Lowest cost | 0.3 | 0.6 | 0.1 | 0.75 | – |
| Best quality | 1.0 | 0 | 0 | 0.85 | – |
| Fastest | 0.3 | 0.1 | 0.6 | 0.75 | – |
| Token saver | 0.3 | 0.6 | 0.1 | 0.75 | Short-answer instruction and lower length limit |

```text
rank(prompt, complexity c, preference):
  for each model m: check availability (key set, not blocked, budget left, Ollama running)
  for each available m: compute S(m)
  eligible = available models with Q(m, c) >= minimum quality
  if eligible is not empty: choose the highest S
  else if any model is available: choose the highest Q
  else: report that no model is available
  ideal = the choice if every model were online
  if ideal is offline: tell the user "best fit is X, falling back to Y"
```

**Worked example** (Medium prompt, 100 characters, Balanced, all models online, design-time speeds) [ESTIMATED]:

| Model | Q | Cost | Delay | Score | Result |
|---|---|---|---|---|---|
| Llama 3.2 3B | 0.55 | $0 | 12.8 s | 0.0750 | Below the quality bar |
| **Gemini 3.5 Flash-Lite** | 0.80 | $0.001267 | 3.0 s | **0.1023** | **Chosen** |
| GPT-4o-mini | 0.82 | $0.000309 | 6.85 s | 0.1016 | Eligible |
| GPT-4o | 0.90 | $0.005143 | 9.05 s | 0.0086 | Eligible |

Gemini: 0.5×0.80 − 0.3×0.8361 − 0.2×(3000/12800) = 0.4000 − 0.2508 − 0.0469 = **0.1023**.

**Two points an examiner may raise:**

- **The gap is tiny** (0.1023 against 0.1016). With the speeds logged so far, GPT-4o-mini now wins this case. Small changes in assumptions can change the Medium choice.
- **Gemini Flash-Lite is not the cheapest cloud model here.** Its output price is about four times GPT-4o-mini's. Balanced picks it because it is assumed to be faster.

**Why a quality bar:** without it, a free weak model could win a hard prompt on price. **Why a log scale:** request costs run from $0 to about $0.012. On a plain scale, every model except GPT-4o would look almost free and cost would stop mattering.

**What each setting picks** for a 100-character prompt, using design-time speeds [ESTIMATED]:

| Optimise for | Low | Medium | High |
|---|---|---|---|
| Balanced | Llama 3.2 3B | Gemini Flash-Lite | GPT-4o |
| Lowest cost | Llama 3.2 3B | GPT-4o-mini | GPT-4o |
| Best quality | GPT-4o | GPT-4o | GPT-4o |
| Fastest | Gemini Flash-Lite | Gemini Flash-Lite | GPT-4o |
| Token saver | Llama 3.2 3B | GPT-4o-mini | GPT-4o |

GPT-4o is the only model above the quality bar for High prompts, so every setting picks it.

### 6.8 A10: estimating tokens, cost and delay

```text
input tokens  ≈ ceil(characters / 4) + 32            (32 = the system prompt)
output tokens = 150 (Low), 500 (Medium), 1200 (High)   ×0.5 for Token saver
cost          = (input × input price + output × output price) / 1,000,000
delay         = base + ms per token × output tokens    (a starting assumption)
```

Once a model has at least 3 successful answers at a complexity level, the delay becomes the average of its last 50. After the call, cost is recalculated from the **actual** token counts returned by the provider.

**How good are the length assumptions?** In the log, Gemini answers averaged 662 tokens for Low, 531 for Medium and 1,840 for High [MEASURED, 16 calls]. The assumption for Low (150) is far too short for this model, and High is about 50% too low.

### 6.9 A11: retry, blocking and fallback

```text
call(model):
  try up to 3 times (1 call + 2 retries), waiting 1 s then 2 s
     on timeout, lost connection or HTTP 408/409/429/5xx: retry
     on "no credits", "quota", "billing", "not found": stop; block the model for 10 minutes
     on any other error (such as a wrong key): stop

generate(prompt, model):
  loop: try call(model); on failure, log it and pick a fallback
  fallback = cheapest untried model with higher quality, else the best untried model
  if nothing is left: return an error
```

**Why block:** retrying an account with no credits only wastes time. Blocked models are skipped by the router for 600 seconds. The block is kept in memory, so restarting the backend clears it.

### 6.10 A12: escalation

When the user clicks **Not satisfied**, the app offers the cheapest available model that has not been tried for this prompt and has a higher expected quality at that level, ordered by tier and then output price. The user can also pick any other available model. Examples with all models online: Llama → Gemini → GPT-4o for Low; Gemini → GPT-4o-mini → GPT-4o for Medium; Gemini → GPT-4o for High.

The full escalation path passes an automated test. The live log has "not satisfied" ratings but **no completed live escalation** yet. Do one during the screenshot session.

### 6.11 A13: response cache

```text
lookup(prompt, vector):
  candidates = latest good answer per prompt, not rejected, less than 7 days old
  if normalised text matches exactly: return it (similarity 1.0)
  for candidates from most to least similar:
     if cosine similarity < 0.97: stop
     if both prompts contain the same numbers: return it
  return nothing

cosine(a, b) = a · b          (both vectors have length 1)
```

| Prompt pair | Similarity | Cached answer offered? |
|---|---|---|
| "TCP vs UDP" and "difference between TCP and UDP" | 0.978 | Yes |
| Reverse a string in Python, and the same in Java | 0.959 | No |
| Capital of France, and capital of Germany | 0.795 | No |

These values were recorded during development and are in the README. The threshold was set by checking examples like these, not by a formal study. The number check stops "15 + 27" from reusing the answer to "15 + 28".

### 6.12 A14: budget and savings

```text
month spend  = sum of cost of successful calls this month (UTC)
status       = warning at 80% of the limit, exceeded at 100%
exceeded     -> paid models become unavailable; Llama and saved answers still work

baseline     = GPT-4o price × tokens of the prompt's first answer
saving       = 1 − (everything spent on the prompt) / baseline
```

Escalations and repeated sends count against us, which is fair. The weakness is that the baseline assumes GPT-4o would have produced the same number of tokens as the model that answered.

### 6.13 A15: automatic judge [PROPOSED]

Phase-I proposed that GPT-4o-mini rate each answer from 0 to 10 and escalate below 7. LLM judges are an accepted method but have known biases, such as favouring longer answers [35]. Building this would close gap G2 and allow objective O3 to be measured.

## 7. Technology stack

Versions are those installed on the development laptop on 15 December 2026 [MEASURED].

| Layer | Technology | Version | Why we chose it | Alternative considered |
|---|---|---|---|---|
| Language | Python | 3.14.4 | Strong machine-learning libraries | – |
| Backend | FastAPI | 0.168.0 | Input checking and automatic API docs at `/docs` | Flask: less built in |
| Server | Uvicorn | 0.56.0 | Standard server for FastAPI | – |
| HTTP client | httpx | 0.29.0 | Timeouts, and can be simulated in tests | requests |
| Embeddings | sentence-transformers | 6.3.0 | Loads BGE and MiniLM in one line | Paid embedding API |
| ML runtime | PyTorch (CPU) | 2.15.0 | Runs the embedding model locally | – |
| ML | scikit-learn | 1.10.0 | Classifiers, grid search and metrics together | Deep-learning framework: unnecessary at this size |
| Data | NumPy, pandas | 2.5.5, 3.1.2 | Vectors and CSV handling | – |
| Model file | joblib | 1.6.0 | Saves the trained pipeline | pickle |
| Database | SQLite | With Python | No server to install; one file | PostgreSQL: more than a single-user prototype needs |
| Frontend | React with TypeScript | 19.3.1, 5.9.3 | Full control of pages; type checking | Streamlit, used first and replaced |
| Build tool | Vite | 8.4.2 | Fast start; forwards `/api` to the backend | Create React App |
| Styling | Tailwind CSS | 3.4.19 | Consistent design without large CSS files | Bootstrap |
| Charts | Recharts | 3.11.3 | React-native charts | Plotly, used with Streamlit |
| Routing | React Router | 7.18.7 | Separate pages with working back button | – |
| Local LLM | Ollama with Llama 3.2 3B | `llama3.2:3b` | Free, private, works offline | Running weights directly |
| Cloud LLM | Gemini 3.5 Flash-Lite | API | Low cost, free tier | – |
| Cloud LLM | GPT-4o-mini, GPT-4o | API | Two price levels from one provider | – |
| Speech and language | Sarvam AI | `saaras:v4`, `mayura:v1`, `sarvam-translate:v1` | Built for Indian languages | Google or Whisper services |
| Testing | pytest | 9.2.0 | Simple, readable tests | unittest |
| Version control | Git, GitHub | – | Team history | – |
| Editor | Antigravity IDE with Claude Code | – | Used for development; see section 16 | VS Code |

**Laptop used:** Windows 11, 15.4 GB RAM, Intel Arc integrated graphics. Llama runs on the CPU.

The "alternative considered" column gives our reasoning now. Only Streamlit, Plotly, MiniLM, TF-IDF, SVM and Logistic Regression were actually tried.

## 8. Diagrams

Each diagram below has an editable `.mmd` file and a rendered `.svg` and `.png` in `diagrams/`. To edit one, paste the `.mmd` file into [mermaid.live](https://mermaid.live), or import it into draw.io. The architecture diagram is in section 4.1 and the flowchart in section 5.2.

PlantUML versions of the use case, class and sequence diagrams are in `diagrams/*.puml`. They were **not rendered or checked** on this machine, so preview them before use.

### 8.1 Use case diagram

```mermaid
%% name: 03_use_case
flowchart LR
  U(["👤 User"])
  subgraph SYS["IntelliRoute"]
    direction TB
    UC1(["Ask by text"])
    UC2(["Ask by voice"])
    UC3(["Choose Optimise for"])
    UC4(["Review chosen model and scores"])
    UC5(["Change the model"])
    UC6(["Use a saved answer"])
    UC7(["Get the answer"])
    UC8(["Rate the answer"])
    UC9(["Try a stronger model"])
    UC10(["View dashboard, export CSV"])
    UC11(["Search history"])
    UC12(["Classify complexity"])
    UC13(["Translate"])
    UC14(["Fall back to another model"])
  end
  L(["🖥️ LLM providers"])
  S(["🖥️ Sarvam AI"])
  U --- UC1 & UC2 & UC3 & UC4 & UC5 & UC6 & UC7 & UC8 & UC10 & UC11
  UC1 -. include .-> UC12
  UC2 -. include .-> UC12
  UC9 -. extend .-> UC8
  UC14 -. extend .-> UC7
  UC13 -. extend .-> UC12
  UC7 --- L
  UC2 --- S
  UC13 --- S
```

### 8.2 Data flow diagram, level 0

```mermaid
%% name: 04_dfd_level0
flowchart LR
  U["User"]
  P(("0<br/>IntelliRoute"))
  L["LLM providers<br/>Ollama, Gemini, OpenAI"]
  S["Sarvam AI"]
  U -- "prompt or audio, preference, rating" --> P
  P -- "analysis, answer, cost, dashboard" --> U
  P -- "English prompt, system prompt" --> L
  L -- "answer, token counts" --> P
  P -- "audio, text" --> S
  S -- "transcript, translation" --> P
```

### 8.3 Data flow diagram, level 1

```mermaid
%% name: 05_dfd_level1
flowchart TB
  U["User"]
  P1(("1<br/>Prepare<br/>prompt"))
  P2(("2<br/>Classify"))
  P3(("3<br/>Route"))
  P4(("4<br/>Generate"))
  P5(("5<br/>Feedback"))
  P6(("6<br/>Analyse<br/>usage"))
  D1[("D1 prompts")]
  D2[("D2 responses")]
  D3[("D3 trained classifier")]
  S["Sarvam AI"]
  L["LLM providers"]
  U -- "text or audio" --> P1
  P1 <-- "speech, translation" --> S
  P1 -- "English text" --> P2
  D3 -- "weights" --> P2
  P2 -- "level, vector" --> P3
  D2 -- "speeds, month spend, saved answers" --> P3
  P3 -- "decision, vector" --> D1
  P3 -- "chosen model" --> U
  U -- "send" --> P4
  D1 -- "English text" --> P4
  P4 <-- "prompt, answer" --> L
  P4 -- "tokens, cost, time" --> D2
  P4 -- "answer" --> U
  U -- "rating" --> P5
  P5 -- "rating" --> D2
  D1 --> P6
  D2 --> P6
  P6 -- "dashboard, history" --> U
```

### 8.4 Sequence diagram: ask and answer

```mermaid
%% name: 06_sequence_answer
sequenceDiagram
  actor U as User
  participant W as React app
  participant A as FastAPI
  participant P as PromptPipeline
  participant R as Router
  participant C as ResponseCache
  participant D as SQLite
  participant I as InferenceService
  participant M as LLM provider
  U->>W: Type prompt, click Analyse
  W->>A: POST /analyze/text
  A->>P: analyze_text()
  P-->>A: English text, level, vector
  A->>R: rank(text, level, preference)
  R->>D: latency_stats(), month_spend()
  R-->>A: scores, chosen model, ideal model
  A->>C: lookup(text, vector)
  C-->>A: saved answer or nothing
  A->>D: create_prompt()
  A-->>W: analysis, routing, cache offer
  W-->>U: Analysis page
  U->>W: Click Send
  W->>A: POST /generate
  A->>I: generate(prompt_id, model_id)
  I->>M: generate(prompt, limit, system prompt)
  M-->>I: answer, token counts
  I->>D: create_response()
  I-->>A: answer, cost, time
  A-->>W: JSON
  W-->>U: Answer page
```

### 8.5 Sequence diagram: failure and escalation

```mermaid
%% name: 07_sequence_fallback_escalation
sequenceDiagram
  actor U as User
  participant W as React app
  participant I as InferenceService
  participant R as Router
  participant O as OpenAI
  participant G as Gemini
  participant D as SQLite
  U->>W: Send a hard prompt to GPT-4o
  W->>I: generate(gpt-4o)
  I->>O: request
  O-->>I: HTTP 429, no credits
  Note over O,I: Not retried. GPT-4o blocked for 10 minutes
  I->>D: save failed attempt
  I->>R: fallback_model(high, tried)
  R-->>I: gemini-3.5-flash-lite
  I->>G: request
  G-->>I: answer
  I->>D: save answer, reason = fallback
  I-->>W: answer and failed attempts
  U->>W: Not satisfied
  W->>I: feedback(satisfied = false)
  I->>R: next_model(high, tried, current)
  alt a stronger model is available
    R-->>W: offer that model
    U->>W: Accept
    W->>I: generate(next model, reason = escalation)
  else none available
    R-->>W: offer any other available model
  end
```

### 8.6 Class diagram

```mermaid
%% name: 08_class_diagram
classDiagram
  class PromptPipeline {
    +int max_prompt_chars
    +analyze_text(text, source_language) dict
    +analyze_voice(audio, language_code) dict
    +translate_output(text, target) dict
  }
  class LanguageService {
    +detect(text, hint) Detection
    +to_english(text, source) Translation
    +from_english(text, target) Translation
  }
  class SarvamClient {
    +configured bool
    +identify_language(text)
    +translate(text, source, target, model)
    +transcribe(audio) Transcription
  }
  class ComplexityClassifier {
    +load(path) ComplexityClassifier
    +predict(text) ComplexityResult
  }
  class Router {
    +float min_quality
    +availability(spec)
    +rank(text, complexity, preference) RoutingDecision
    +next_model(complexity, tried, current) ModelSpec
    +fallback_model(complexity, tried, failed) ModelSpec
  }
  class ModelSpec {
    +str id
    +int tier
    +dict quality
    +float input_cost_per_m
    +float output_cost_per_m
    +cost(input_tokens, output_tokens) float
  }
  class RoutingDecision {
    +str recommended_model
    +str ideal_model
    +str reason
    +list candidates
  }
  class InferenceService {
    +generate(prompt_id, model_id) dict
    +serve_from_cache(prompt_id, source_id) dict
    +feedback(response_id, satisfied) dict
  }
  class ResponseCache {
    +float similarity
    +lookup(text, embedding) dict
  }
  class Database {
    +create_prompt()
    +create_response()
    +latency_stats()
    +month_spend()
    +cache_candidates()
  }
  class _HTTPProvider {
    +int max_retries
    +blocked_reason(model)
    #_post(path, payload)
  }
  class OpenAIProvider
  class GeminiProvider
  class OllamaProvider
  _HTTPProvider <|-- OpenAIProvider
  _HTTPProvider <|-- GeminiProvider
  _HTTPProvider <|-- OllamaProvider
  PromptPipeline --> LanguageService
  PromptPipeline --> ComplexityClassifier
  PromptPipeline --> SarvamClient
  LanguageService --> SarvamClient
  Router o-- ModelSpec
  Router ..> RoutingDecision : creates
  Router --> _HTTPProvider : checks
  InferenceService --> Router
  InferenceService --> _HTTPProvider : calls
  InferenceService --> LanguageService
  InferenceService --> Database
  ResponseCache --> Database
```

`available()` and `generate()` are defined in each of the three provider classes, not in the base class.

### 8.7 Database (ER) diagram

```mermaid
%% name: 09_er_diagram
erDiagram
  prompts ||--o{ responses : "has"
  responses |o--o{ responses : "cache_source_id"
  prompts {
    int id PK
    text created_at
    text input_mode
    text original_text
    text language_code
    text english_text
    text complexity
    real confidence
    text probabilities "JSON"
    text recommended_model
    text routing "JSON"
    text preference
    real classification_ms
    real routing_ms
    blob embedding "384 floats"
  }
  responses {
    int id PK
    int prompt_id FK
    int attempt_no
    text model_id
    text route_reason
    text status "ok or error"
    text response_text
    int input_tokens
    int output_tokens
    real cost_usd
    real baseline_cost_usd
    real latency_ms
    text error
    text fallback_from
    text feedback
    int cache_source_id
    real cache_similarity
  }
```

`cache_source_id` refers to another response but is not declared as a foreign key in the database. A few minor columns are left out of the diagram.

### 8.8 Classifier training and prediction

```mermaid
%% name: 10_classifier_pipeline
flowchart TB
  subgraph T["Training, run once"]
    D["479 labelled prompts"] --> NCV["Nested cross-validation<br/>8 candidates"] --> BEST["BGE-small + MLP"]
    BEST --> TEST["Test set A: 225<br/>Test set B: 36"]
    BEST --> REFIT["Refit on 704 prompts<br/>479 + test set A"] --> SAVE[("Saved classifier")]
  end
  subgraph S["Prediction, every prompt"]
    X["English prompt"] --> E["BGE embedding, 384"]
    X --> F["Structural features, 10"]
    E --> MLP["MLP, 256 units"]
    F --> MLP
    MLP --> PR["P low, medium, high"] --> DEC["Lowest expected cost"] --> LAB["Level"]
  end
  SAVE --> MLP
```

### 8.9 Deployment diagram

```mermaid
%% name: 11_deployment
flowchart LR
  subgraph PC["Developer laptop, Windows 11"]
    B["Browser"]
    V["Vite server<br/>127.0.0.1:5180"]
    F["Uvicorn + FastAPI<br/>127.0.0.1:8001"]
    O["Ollama<br/>port 11434"]
    Q[("data/intelliroute.db")]
    B --> V -- "/api" --> F
    F --> O
    F --> Q
  end
  subgraph NET["Internet"]
    G["Gemini API"]
    A["OpenAI API"]
    S["Sarvam API"]
  end
  F --> G
  F --> A
  F --> S
```

## 9. Use cases and examples

### 9.1 Real-world use cases

| # | Use case | Example prompts | How routing helps |
|---|---|---|---|
| 1 | **College help desk** | "What are the library timings?" / "Compare CSE and AI&ML for a career in robotics" | Most questions are simple and can stay on the free local model |
| 2 | **Student study assistant** | "Define RAM" / "Explain TCP vs UDP" / "Prove there are infinitely many primes of the form 4n+3" | Difficulty varies widely within one subject |
| 3 | **Coding assistant** | "Syntax of a Python for loop" / "Check whether a string is a palindrome" / "Design a chat backend for 5 crore users" | The strongest model is used for design, not for syntax |
| 4 | **Small-business support** | "What are your hours?" / "Write a reply to a delayed-order complaint" | The monthly budget stops surprise bills |
| 5 | **Regional-language access** | A farmer asks a crop question by voice in Kannada | Speech and translation wrap the same router |
| 6 | **Company AI gateway** | Mixed requests from several teams | One log of cost, and no dependence on one provider |
| 7 | **Privacy-sensitive drafting** | Simple questions about an internal note | The user can pick local Llama so the prompt is not sent to a cloud LLM |

These are intended applications. IntelliRoute has only been used by the team. For use cases 1 and 4, the app has no access to the organisation's own documents, so it cannot actually know library timings or opening hours; that would need a knowledge base [PROPOSED]. For use case 7, the router does not detect sensitive prompts by itself, and non-English text still goes to Sarvam.

### 9.2 Examples from our own log [MEASURED]

| Prompt | Level | Recommended | Answered by | Tokens in / out | Cost | Time | Shows |
|---|---|---|---|---|---|---|---|
| What is the capital of Australia? (Lowest cost) | Low | Llama 3.2 3B | Llama 3.2 3B | 53 / 19 | $0 | 7.3 s | Free local answer |
| Difference between TCP and UDP, one example each | Medium | Gemini | Gemini | 38 / 368 | $0.000931 | 3.2 s | Normal routing |
| Explain TCP vs UDP with examples | Medium | Gemini | Saved answer | 0 / 0 | $0 | 0.6 ms | Semantic cache, similarity 0.978 |
| TCP and UDP with examples (Token saver) | Medium | GPT-4o-mini | Gemini, fallback | 42 / 88 | $0.000233 | 0.8 s | Short answer, two failed attempts first |
| Car-rental schema and REST API design | High | GPT-4o | Gemini, fallback | 55 / 2,270 | $0.005692 | 13.5 s | Fallback when OpenAI has no credits |

Costs are calculated at list price. The Gemini calls were made on the free tier, so nothing was billed.

### 9.3 Use case description for the report

| Field | Ask a question and get an answer |
|---|---|
| Actor | User; supporting: LLM provider, Sarvam AI |
| Precondition | The backend is running and at least one model is available |
| Main flow | 1. User enters a prompt and a setting. 2. System analyses it and shows the level, chosen model and scores. 3. User clicks Send. 4. System calls the model, logs the result and shows the answer. 5. User rates it. |
| Alternative 2a | A saved answer exists: the user may accept it at no cost |
| Alternative 3a | The user picks another model; it is logged as an override |
| Exception 4a | The model fails: the system falls back to another model |
| Exception 4b | No model is left: the system shows an error |
| Extension 5a | Not satisfied: the system offers a stronger model |
| Postcondition | Prompt, decision, tokens, cost, time and rating are stored |

## 10. Implementation guide and code screenshots

### 10.1 Folder structure

```text
Mini project/
├── intelliroute/
│   ├── api/main.py            endpoints and start-up
│   ├── classifier/            features, embeddings, decision, training, model
│   ├── llm/providers.py       OpenAI, Gemini and Ollama clients; system prompts
│   ├── routing/               registry (models and prices) and router (scoring)
│   ├── services/              pipeline, language, sarvam, inference, cache, analytics
│   ├── storage/db.py          SQLite
│   ├── config.py              settings from .env or the environment
│   └── languages.py           supported languages
├── frontend/src/              React pages, components and API client
├── data/                      training and test prompts, labelling rules, database
├── artifacts/                 trained classifier and its metrics
├── scripts/                   dataset building and training
└── tests/                     66 automated tests
```

### 10.2 API endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Status of models, classifier and budget |
| GET | `/languages`, `/models`, `/classifier/metrics` | Supported languages, model registry, training results |
| POST | `/analyze/text`, `/analyze/voice` | Analyse and route a prompt |
| POST | `/transcribe` | Speech to text for the microphone button |
| POST | `/prompts/{id}/route` | Re-route after "Optimise for" changes |
| POST | `/generate` | Call the model |
| POST | `/responses/{id}/feedback` | Save the rating; suggest the next model |
| POST | `/cache/use` | Use a saved answer |
| POST | `/translate` | Translate English text |
| GET | `/prompts/{id}`, `/history`, `/analytics`, `/budget` | Records and dashboard data |

Error codes: 422 invalid input, 404 not found, 413 recording too large, 502 provider failure, 503 Sarvam key missing.

### 10.3 Code sections to screenshot

Line numbers match the project folder on 15 December 2026. Check them again if the code changes.

| # | Priority | File and lines | What it shows | Suggested caption |
|---|---|---|---|---|
| C1 | Must | `intelliroute/routing/router.py` 135–182 | `rank()`: estimating, scoring and filtering | Quality-aware model selection |
| C2 | Must | `intelliroute/routing/router.py` 40–54, 59–72 | Weights, quality bar, log cost | Routing preferences and cost normalisation |
| C3 | Must | `intelliroute/classifier/decision.py` 17–31 | Cost matrix and decision rule | Cost-sensitive decision rule |
| C4 | Must | `intelliroute/classifier/model.py` 54–85 | Embedding, features, probabilities, label | Complexity prediction |
| C5 | Must | `intelliroute/services/inference.py` from line 72 | The `while True` fallback loop | Automatic fallback |
| C6 | Must | `intelliroute/llm/providers.py` 88–113 | Retry, back-off and blocking | Failure handling |
| C7 | Must | `intelliroute/llm/providers.py` 20–27 | The two system prompts | System prompts |
| C8 | Must | `intelliroute/routing/registry.py` 50–76 | Four models with prices | Model registry |
| C9 | Should | `intelliroute/classifier/training.py` 82–109 | The eight candidates | Candidate classifiers |
| C10 | Should | `intelliroute/classifier/training.py` 180–290 | Nested cross-validation loop | Training and selection |
| C11 | Should | `intelliroute/classifier/features.py` 22–54 | Ten features | Structural features |
| C12 | Should | `intelliroute/services/cache.py` 43–69 | Exact and semantic lookup | Semantic cache |
| C13 | Should | `intelliroute/routing/router.py` 206–234 | `_ideal`, `next_model`, `fallback_model` | Best fit, escalation and fallback |
| C14 | Should | `intelliroute/services/analytics.py` 26–70 | Budget status and savings | Budget and savings |
| C15 | Should | `intelliroute/storage/db.py` 18–75 | Tables and migrations | Database schema |
| C16 | Should | `intelliroute/api/main.py` 151–162, 210–213 | `_route` and `/analyze/text` | Analysis endpoint |
| C17 | Optional | `intelliroute/services/language.py` 132–156 | Layered language detection | Language detection |
| C18 | Optional | `frontend/src/pages/AnalysisPage.tsx` 48–75 | Live re-routing and Send | Analysis page logic |
| C19 | Optional | `frontend/src/components/PromptBox.tsx` 38–60 | Microphone recording | Voice input |
| C20 | Optional | `tests/test_classifier_and_api.py` 89–115 | Feedback and escalation test | Escalation test |

**Tips:** use a light theme at about 14 pt, keep line numbers visible, show 25–45 lines per image, and never capture `.env` or a terminal that shows a key.

## 11. Prompts

### 11.1 System prompts sent to the models [IMPLEMENTED]

There are exactly two, both in `intelliroute/llm/providers.py`. They are copied here word for word.

**Standard**, for Balanced, Lowest cost, Best quality and Fastest:

```text
You are a helpful assistant. Answer accurately and clearly in English. Use Markdown formatting where it improves readability.
```

**Concise**, for Token saver:

```text
You are a helpful assistant. Answer accurately in English, as briefly as possible: give only the essential answer, with no preamble, repetition or optional detail.
```

"In English" is deliberate. The app translates the answer itself when another language is chosen.

| Level | Normal answer limit | Token saver limit |
|---|---|---|
| Low | 1,024 tokens | 256 |
| Medium | 2,048 | 768 |
| High | 4,096 | 1,536 |

### 11.2 Data-generation prompt: written but not used

`scripts/generate_training_prompts.py` asks Gemini for labelled prompts. The request is built from the labelling rules, a level, one of 24 subject areas, style rules, and a required JSON format:

```text
{labelling rubric}

Write 12 distinct user prompts in the domain '{domain}' that belong to the {LEVEL} complexity class under this rubric. {extra instruction for the level}
Vary the prompts a lot:
- lengths from 3 words to about 60 words
- questions, commands, casual chat, formal requests
- some in Indian English (lakh, crore, rupees and so on), some with small typos or lowercase
- different user types: students, developers, business owners, curious people
Do not number the prompts. Do not repeat a template. Each prompt must be something a real user would type to a chatbot.
Return JSON: {"prompts": ["...", "..."]}
```

The free Gemini tier allowed too few requests per day, so **no prompt from this script is in the training data**. Do not say that Gemini generated the dataset.

### 11.3 Prompt engineering techniques

| Technique | Where | Example |
|---|---|---|
| Role instruction | Both system prompts | "You are a helpful assistant" |
| Output constraints | Concise prompt | "only the essential answer, with no preamble" |
| Format instruction | Standard prompt | "Use Markdown formatting where it improves readability" |
| Instruction plus a hard limit | Token saver | Short-answer instruction with a lower token limit |
| Rules supplied in the prompt | Data-generation script | The full labelling rubric |
| Structured output | Data-generation script | JSON schema |
| Diversity constraints | Data-generation script | Length, tone and user-type rules |

We do not use few-shot examples, chain-of-thought instructions or prompt chaining. Do not list them.

### 11.4 Development prompt history

IntelliRoute was developed by giving instructions to an AI coding assistant, Claude Code with Claude Opus 5.5, inside the Antigravity IDE. The table lists the team's actual messages from the saved session, in order. Times are IST. Spelling is kept as typed.

| # | Date, time | Prompt | Outcome |
|---|---|---|---|
| 1 | 12 Dec, 13:38 | Project context document: overview, Phase-I methodology, targets and rules; "This message is for context only" | Context set; no code |
| 2 | 12 Dec, 13:38 | "build from 1 to 5" with the 14-item feature list (11.5) | Input, voice, translation, classification |
| 3 | 12 Dec, 14:00 | "build 6 to 11" | Scoring, override, sending, keys, feedback, escalation |
| 4 | 12 Dec, 14:22 | "use proper algorithms for prompt classificatiion- a sample image i have sent where a even difficult prompt is classified as medium - it should be difficult right now its rule based and its using fixed variables - i want to employ a algorithm so that classification is nice" | The first classifier (TF-IDF, keyword lists, Logistic Regression) was replaced by embeddings, an MLP, nested CV and the cost-sensitive rule |
| 5 | 12 Dec, 15:08 | "build remaining all features" | Dashboard, preferences, history, cache, budget |
| 6 | 12 Dec, 15:40 | "push all of it in this main branch of github" | First commit, `ed01c44` |
| 7 | 12 Dec, 16:27 | Six-point frontend request (11.6) | React frontend |
| 8 | 12 Dec, 17:03 | "yes push to main" | Commits `3e4b1bd` and `25ab096` |
| 9 | 13 Dec, 14:02 | "now that ollama model isnt installed locallly can u give me steps how to install it locally" | Ollama and Llama 3.2 3B running |
| 10 | 14 Dec, 11:54 | Request for a PDF guide to the algorithms and technologies | 14-page guide |
| 11 | 14 Dec, 12:07 | "this is way too much where is the main thing- the algorithms basically we want introduction and overview algorithms and tech stack…" | 8-page guide |
| 12 | 14 Dec, 19:04 | "give me list of sample 2 easy medium difficult prompts no to check and input" | Sample prompts |
| 13 | 14 Dec, 19:08 | "see hard one its still routing back to gemini flash- ik gpt isnt there- but can u do smtg- atleast show that" | "Best fit" notice for offline models |
| 14 | 15 Dec, 10:22 | Request for this master reference | This document |

Short operational messages ("is it done?", "run it locally", "okay done thank you") and interrupted messages are left out. Some messages also included screenshots. Prompts 10 and 14 are summarised because of their length.

### 11.5 The feature list given in prompt 2

Source: `mini proj functions.txt`. Lightly shortened.

1. First input a prompt.
2. Voice or text, multilingual, using a Sarvam API key, with both options as buttons.
3. Translate the input to English before understanding its meaning.
4. Output can be multilingual too.
5. Understand the prompt and classify it as low, medium or high.
6. Select the model using the selection score, and show which model is chosen.
7. The user can change the model.
8. On Send, route to that model.
9. Placeholders for the API keys in environment variables.
10. Feedback once the response reaches the user.
11. If not satisfied, ask whether to route to the next model or let the user choose.
12. Dashboard showing tokens, latency and so on for each prompt.
13. Options for token, cost or latency optimisation.
14. Search history and caching.

### 11.6 The frontend request in prompt 7

In summary: show the answer on a new page with a back button; remove the detected-language and system-status panels; make "Optimise for" work properly; put a voice button inside the prompt box; follow the look of the team's RTI Navigator frontend with slightly larger fonts and short "why this is needed" notes; and ask if anything is unclear.

The assistant asked three questions. The team chose to **rebuild in React**, to open the answer on a **new page in the same tab**, and to **re-route live** when "Optimise for" changes.

### 11.7 What the history shows

Use this for the "methodology" discussion in the report.

- **Work was split into stages** (features 1–5, 6–11, 12–14) and each stage was checked before the next.
- **A real failure drove the main technical change.** Prompt 4 named the wrong result, the expected result and the suspected cause, which led to the learned classifier.
- **Feedback shortened and focused the output** (prompts 7 and 11).

## 12. Testing and results

### 12.1 Automated tests [MEASURED]

Run on 15 December 2026: **66 passed, 0 failed, in under a minute.** The TypeScript type check also passes. The full output is in `evidence/pytest_output.txt`.

| Test file | Tests | Covers |
|---|---|---|
| `test_routing.py` | 21 | Scoring, quality bar, preferences, fallback choice, providers, retries, blocking, best-fit notice |
| `test_classifier_and_api.py` | 13 | Classifier output, decision rule, API flow, escalation, override, fallback |
| `test_features_12_14.py` | 15 | Budget, cache rules, token saver, re-routing, voice flow, analytics, database upgrade |
| `test_preprocess_and_language.py` | 11 | Cleaning, script detection, English check, chunking |
| `test_sarvam_client.py` | 6 | Request format, retries, missing key |

**What the tests do not cover:** the cloud and Ollama providers, and Sarvam, are simulated, so the tests prove our logic and not the real services. There are no automated frontend tests, no load tests and no security tests.

### 12.2 Datasets and where they came from

| Set | Prompts (Low / Medium / High) | Use | Who wrote it |
|---|---|---|---|
| Training, `data/training_prompts.csv` | 479 (162 / 165 / 152) | Training and cross-validation | AI assistant, following the rubric |
| Test set A, `data/complexity_dataset.csv` | 225 (75 / 75 / 75) | Held-out test | AI assistant |
| Test set B, `data/challenge_prompts.csv` | 36 (12 / 12 / 12) | Hard cases | AI assistant; includes the team's own failing prompt |

**This must be stated honestly.** The README and some code comments call these sets "hand-written", and one comment says "by the team". The session history shows the AI coding assistant wrote all three. There is no record of a team member checking the labels independently.

**Why it matters:** the training and test prompts have the same author and the same rules, so they probably resemble each other more than real user prompts would. Accuracy on real traffic may be lower.

**Suggested wording:** *"The classifier was trained and evaluated on 740 synthetic prompts written with an AI assistant under a fixed labelling rubric. Validation on real user prompts with independent labels is future work."*

**Also note:** test set A was the training data of the first, discarded classifier. It was held out when the current models were compared.

**Safeguard in place:** `scripts/build_training_set.py` removes near-duplicates, and removes training prompts that share 80% or more of their words (Jaccard similarity) with a test prompt.

**Labelling rules in brief:** Low means a small model can answer in one step. Medium means an explanation or a standard, bounded task. High means deep reasoning, expertise or a large piece of work. Length does not decide the label.

### 12.3 Comparison of eight classifiers [MEASURED]

Source: `artifacts/classifier_metrics.json`, trained on 12 December 2026. All scores use the cost-sensitive rule.

| Model | CV macro-F1 | Test A accuracy | Test B accuracy |
|---|---|---|---|
| TF-IDF + Logistic Regression, the Phase-I idea | 0.923 ± 0.024 | 91.6% | 94.4% |
| MiniLM + Logistic Regression | 0.948 ± 0.024 | 90.7% | 97.2% |
| MiniLM + SVM | 0.946 ± 0.024 | 90.2% | 97.2% |
| MiniLM + MLP | 0.959 ± 0.027 | 92.4% | 97.2% |
| BGE-small + Logistic Regression | 0.967 ± 0.015 | 92.9% | 97.2% |
| BGE-small + SVM | 0.946 ± 0.023 | 92.4% | 97.2% |
| **BGE-small + MLP, selected** | **0.973 ± 0.011** | **94.7%** | 94.4% |
| MiniLM + Logistic Regression, no structural features | 0.921 ± 0.021 | 89.8% | 94.4% |

Random Forest, mentioned in Phase-I, was not tested. On test B, one prompt is 2.8 points, so 94.4% against 97.2% is a difference of a single prompt.

### 12.4 Results of the selected model on test set A [MEASURED]

| True \ Predicted | Low | Medium | High |
|---|---|---|---|
| **Low** | **71** | 4 | 0 |
| **Medium** | 1 | **68** | 6 |
| **High** | 0 | 1 | **74** |

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Low | 98.6% | 94.7% | 0.966 |
| Medium | 93.2% | 90.7% | 0.919 |
| High | 92.5% | 98.7% | 0.955 |

- **Accuracy 94.7%** (213 of 225). The 95% Wilson confidence interval is 90.9% to 96.9%. **Macro-F1 0.947.**
- **Rated too low:** 0.9% (2 prompts). **Rated too high:** 4.4% (10 prompts).
- **No hard prompt was rated Low.**
- Medium is the weakest class because it borders both others.

### 12.5 The deployed model

After selection, the model was trained again on the training set plus test set A (704 prompts). On test set B, which it never saw, it scored **97.2%** (35 of 36; 95% interval 85.8% to 99.5%). Its one mistake was "python program to find factorial of a number", labelled Medium and predicted Low.

**Do not quote the deployed model's accuracy on test set A.** It scores 100% there because it was trained on those prompts.

### 12.6 Application log [MEASURED]

From a copy of `data/intelliroute.db` taken on 15 December 2026. This is ordinary development and team testing, **not a benchmark**.

| Measure | Value |
|---|---|
| Prompts analysed | 65 |
| Prompts answered | 25 |
| Successful model calls | 23 (16 Gemini, 7 Llama) |
| Failed calls | 9 (5 GPT-4o, 3 GPT-4o-mini, 1 Gemini) |
| Saved answers used | 2 |
| Tokens in / out | 979 / 15,761 |
| Cost at list price | $0.0358 |
| Ratings | 5 (2 satisfied, 3 not) |
| Average / 95th percentile answer time | 10.6 s / 27.7 s |

| Model | Calls | Average time | Speed | Speed assumed in the registry |
|---|---|---|---|---|
| Llama 3.2 3B | 7 | 20.7 s | About 10 tokens/s | 40 tokens/s |
| Gemini 3.5 Flash-Lite | 16 | 6.2 s | About 144 tokens/s | 200 tokens/s |

Speed here is total output tokens divided by total waiting time.

- **Llama is about four times slower than the code assumes.** The local model is free, but on this laptop it is not fast.
- **Failure recovery:** five requests met at least one failure and four were answered automatically. In the fifth, Gemini was overloaded and both OpenAI models had no credits; the user's second attempt worked. That is 80%, from far too few cases to judge the 95% target.
- **Five ratings cannot support a satisfaction claim.** Do not put a satisfaction percentage on a slide.

### 12.7 Routing decision time

| Measure, 37 logged prompts | Value |
|---|---|
| Decisions under 300 ms | 16 |
| Decisions of about 2 s or more | 21 |
| Median routing time | 2,041 ms |
| Median classification time | 101 ms (longest 427 ms) |

**Cause.** Scoring itself is fast, at about 0.5 to 3 ms. Before scoring, the router checks whether Ollama is running, at most once every 15 seconds. The address is `localhost`, which Windows tries first as IPv6. Ollama listens on IPv4, so the check waits out its 2-second timeout before succeeding.

**Proof** [MEASURED], from `evidence/ollama_address_check.py`:

| Address | First check | Repeat check within 15 s |
|---|---|---|
| `http://localhost:11434` | 2,029–2,054 ms | Below 0.01 ms |
| `http://127.0.0.1:11434` | 21–65 ms | Below 0.01 ms |

**Fix without changing code:** set `OLLAMA_BASE_URL=http://127.0.0.1:11434` in `.env` and restart the backend. The total decision should then be about 100–200 ms in most cases [ESTIMATED]. Log some new prompts and report the new median.

The README quotes 25–30 ms per classification. The training script measured 29.5 ms with prompts run back to back. Live requests are slower, with a median of 101 ms.

### 12.8 Limitations

1. No measured answer quality, and no GPT-4o answers at all.
2. Quality priors were set by judgement, so the routing is only as good as those numbers.
3. Synthetic data with no independent labelling.
4. A small and informal usage log.
5. Complexity is a single label. It does not capture subject, such as a model being better at code.
6. Single user. No login, no access control and no cloud deployment.
7. Voice and translation not tested with the live service.
8. Follow-up questions are not supported; each prompt is handled alone.
9. Sarvam charges and laptop electricity are not included in the cost figures.

### 12.9 The benchmark still to run [PROPOSED]

With about $5 to $10 of OpenAI credit (the Phase-I estimate was under $10):

1. Take at least 60 prompts, 20 per level, written by people outside the team if possible.
2. Get a GPT-4o answer and an IntelliRoute answer for each.
3. Hide which is which. Have two team members score both from 0 to 10, or use an LLM judge and check a sample by hand.
4. Report actual cost, mean score and time for both, and quality retention = IntelliRoute mean ÷ GPT-4o mean.

Even 15 prompts done this way would be stronger evidence than any estimate in this document.

## 13. Cost and token pricing

### 13.1 Prices

Checked on 15 December 2026 against the official OpenAI and Google pricing pages [48], [49]. They match `registry.py`.

| Model | Input, per 1M tokens | Output, per 1M tokens | Cached input | Output price against GPT-4o |
|---|---|---|---|---|
| Llama 3.2 3B, local | $0 | $0 | – | No API charge |
| GPT-4o-mini | $0.15 | $0.60 | $0.075 | 16.7× cheaper |
| Gemini 3.5 Flash-Lite | $0.30 | $2.50 | $0.03 | 4× cheaper |
| GPT-4o | $2.50 | $10.00 | $1.25 | – |

- A **token** is about four characters of English.
- Gemini's output price includes its internal "thinking" tokens, and our code counts them.
- "Cached input" is a provider discount that we do not use. It is different from our own response cache.
- Sarvam charges separately. Its pricing page lists translation at ₹20 per 10,000 characters and speech-to-text with translation at ₹30 per hour. IntelliRoute does not add these to its cost figures.

### 13.2 Cost of one request [ESTIMATED]

A 100-character prompt gives 57 input tokens including the system prompt.

| Level (output tokens) | Llama | GPT-4o-mini | Gemini Flash-Lite | GPT-4o |
|---|---|---|---|---|
| Low (150) | $0 | $0.000099 | $0.000392 | $0.001643 |
| Medium (500) | $0 | $0.000309 | $0.001267 | $0.005143 |
| High (1,200) | $0 | $0.000729 | $0.003017 | $0.012143 |

**Example:** GPT-4o, High: (57 × 2.50 + 1,200 × 10.00) ÷ 1,000,000 = **$0.012143**. Output tokens make up almost all of the cost.

### 13.3 IntelliRoute against each model used alone [ESTIMATED]

261 test prompts (88 Low, 86 Medium, 87 High as classified), all models online. Produced by `evidence/cost_simulation.py` using the real classifier and router. No model was called.

| Approach | Total cost | Cost against GPT-4o only | Mean quality [PRIOR] | Prompts at or above the 0.75 bar |
|---|---|---|---|---|
| Llama only | $0 | −100% | 0.551 | 34% |
| GPT-4o-mini only | $0.0985 | −94.0% | 0.780 | 67% |
| Gemini Flash-Lite only | $0.4057 | −75.3% | 0.774 | 67% |
| GPT-4o only | $1.6410 | Baseline | 0.893 | 100% |
| **IntelliRoute, Balanced** | **$1.1683** | **−28.8%** | **0.817** | **100%** |
| **IntelliRoute, Lowest cost** | **$1.0860** | **−33.8%** | **0.823** | **100%** |
| IntelliRoute, Fastest | $1.2024 | −26.7% | 0.850 | 100% |
| IntelliRoute, Best quality | $1.6410 | 0% | 0.893 | 100% |
| IntelliRoute, Token saver | $0.5511 | −66.4% | 0.823 | 100% |

**How to read this:**

- **IntelliRoute is not the cheapest option.** GPT-4o-mini alone costs far less. Our claim is different: IntelliRoute costs less than GPT-4o while keeping every prompt at or above the quality bar. Using a small model alone leaves about a third of prompts below it.
- **Hard prompts dominate the bill.** They are one third of the prompts and about 90% of Balanced's cost, because all of them go to GPT-4o.
- **Token saver is not a like-for-like comparison.** It assumes answers are half as long, while the GPT-4o baseline keeps full-length answers.
- The quality column is an assumption, so this table shows what the design aims for, not what users would experience.

### 13.4 The saving depends on the traffic [ESTIMATED]

Cost per 1,000 requests, 100-character prompts, all models online:

| Low / Medium / High | Llama | GPT-4o-mini | Gemini | GPT-4o | IntelliRoute Balanced | IntelliRoute Lowest cost |
|---|---|---|---|---|---|---|
| 60 / 30 / 10 | $0 | $0.23 | $0.92 | $3.74 | $1.59 (**−57%**) | $1.31 (**−65%**) |
| 50 / 35 / 15 | $0 | $0.27 | $1.09 | $4.44 | $2.26 (**−49%**) | $1.93 (**−57%**) |
| Equal thirds | $0 | $0.38 | $1.56 | $6.31 | $4.47 (**−29%**) | $4.15 (**−34%**) |
| 20 / 30 / 50 | $0 | $0.48 | $1.97 | $7.94 | $6.45 (**−19%**) | $6.16 (**−22%**) |

**Break-even for our 40% target:** Balanced meets it when hard prompts are at most about 22% of traffic, and Lowest cost when they are at most about 27% (the rest split evenly between Low and Medium). The mixes are illustrative. We have no data on real user traffic.

### 13.5 Why the dashboard shows 77.9%

| | Value |
|---|---|
| Spent, at list price | $0.0358 |
| GPT-4o price for the same tokens | $0.1620 |
| Displayed saving | 77.9% |

The arithmetic is right, but the figure does not describe IntelliRoute working as designed:

1. GPT-4o never answered, so every hard prompt went to Gemini, a model **below** our quality bar for hard prompts.
2. The baseline is the GPT-4o price applied to Gemini's and Llama's token counts. GPT-4o was not run.
3. The sample is 25 answered prompts from informal testing.

The simulation confirms the first point: with OpenAI offline, the estimated saving rises to 77.4%, while only 67% of prompts stay at or above the bar.

**Safe wording for slides:** *"Estimated API cost is 29–34% lower than GPT-4o-only on an evenly mixed workload, and 49–57% lower on a 50/35/15 mix. GPT-4o was not run, so quality retention is still to be measured."*

### 13.6 Ways to save more [PROPOSED]

- Fill the gap between GPT-4o-mini and GPT-4o with a mid-priced model that meets the bar for hard prompts. This would have the largest effect.
- Answer hard prompts with a cheaper model first and escalate only when a judge rejects the answer.
- Correct the expected answer lengths using logged values.

## 14. Screenshots, reproduction and deployment

### 14.1 Install

In PowerShell, from the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env          # then add your keys
cd frontend
npm install
cd ..
ollama pull llama3.2:3b         # after installing Ollama from ollama.com
```

You need Python 3.10 or newer (tested on 3.14.4), Node.js 20 or newer (tested on 24.14.1), and Git. The trained classifier is already in `artifacts/`. The first start downloads the BGE model, so do it on a good connection before the review.

### 14.2 Set up a clean demo

Put these lines in `.env`. They change settings only, not code:

```text
OLLAMA_BASE_URL=http://127.0.0.1:11434
DATABASE_PATH=data/demo.db
```

- The first line removes the 2-second routing delay.
- The second starts a new, empty history. This gives clean screenshots and returns routing to its design-time choices. The existing history contains casual test prompts that should not appear in a report or on a projector.
- A system environment variable with the same name overrides `.env`.
- After about three easy prompts on Llama, its real speed replaces the assumption and Balanced may choose GPT-4o-mini for easy prompts. To show Llama reliably, use **Lowest cost**.

### 14.3 Run

```powershell
# Terminal 1: backend
.\.venv\Scripts\python -m uvicorn intelliroute.api.main:app --port 8001

# Terminal 2: frontend
cd frontend
$env:INTELLIROUTE_API_URL = "http://127.0.0.1:8001"
npm run dev
```

Open http://127.0.0.1:5180 for the app and http://127.0.0.1:8001/docs for the API page.

### 14.4 Application screenshots

| # | Screen | How to get it |
|---|---|---|
| S1 | Ask page | Open the app |
| S2 | Low prompt, Llama chosen | "What is the capital of Japan?", Lowest cost |
| S3 | Medium prompt | "Explain the difference between TCP and UDP with one real-world example of each.", Balanced |
| S4 | "Optimise for" changing the model | On S3, click Best quality, then Lowest cost |
| S5 | Candidate score table | Lower part of the S3 page |
| S6 | High prompt, GPT-4o as best fit | "Design a database schema and REST API for a car rental company with multiple branches, bookings, payments and vehicle maintenance tracking." |
| S7 | Fallback answer | Send S6 to GPT-4o with no credits; the answer comes from Gemini |
| S8 | "Best fit: GPT-4o, Unavailable" notice | Analyse another hard prompt within 10 minutes of S7 |
| S9 | Answer with tokens, cost and time | Send S3 |
| S10 | Not satisfied, next model offered | Click Not satisfied on the S2 answer. Do not use S9: rejected answers are never reused, so S12 would fail |
| S11 | Completed escalation | Accept the offer in S10. **Not yet done live** |
| S12 | Saved answer offered | Ask the S3 prompt again |
| S13 | Token saver answer | Send S3 with Token saver; compare token counts with S9 |
| S14 | Dashboard, summary and charts | After the steps above |
| S15 | Dashboard, request table | Scroll down |
| S16 | Budget warning | Set `BUDGET_LIMIT_USD` to a little above current spend, restart, open Dashboard |
| S17 | History with a filter | History page |
| S18 | How it works; dark mode | Navigation bar |
| S19 | Voice input and Kannada answer | **Needs a Sarvam key** |

**S14:** caption the saving as "GPT-4o offline during testing". **S10 and S11** work without OpenAI credits, because the next model offered after Llama is Gemini.

### 14.5 Code, testing and deployment screenshots

| # | Evidence | How to get it |
|---|---|---|
| T1 | Code sections | Table 10.3 |
| T2 | All tests passing | `.\.venv\Scripts\python -m pytest -v` |
| T3 | Type check and build | `cd frontend; npm run build` |
| T4 | Classifier results | Open `artifacts/classifier_metrics.json`. Do not retrain just for a screenshot; it overwrites the saved model |
| T5 | Cost simulation | `.\.venv\Scripts\python Review_II_Reference\evidence\cost_simulation.py` |
| T6 | API documentation | http://127.0.0.1:8001/docs |
| T7 | Health check | http://127.0.0.1:8001/health |
| T8 | Backend and frontend terminals | After 14.3, with no keys visible |
| T9 | Local model | `ollama list` |
| T10 | GitHub repository and commits | Repository page |
| T11 | Database tables | Open `data/demo.db` in DB Browser for SQLite |

### 14.6 Deployment status

**IntelliRoute runs on one laptop. It has not been deployed to a server or the cloud.** Call the screenshots "local deployment".

Before any public deployment, the following would be needed [PROPOSED]: login and rate limits (anyone who can reach the API can spend the budget), HTTPS, a production web server for the built frontend, a server database, a Docker image, and a GPU or hosted service for Llama.

### 14.7 Demo plan and backups

1. Easy prompt on Lowest cost: free local answer.
2. Medium prompt: show the score table, then change "Optimise for".
3. Hard prompt: show best fit and fallback. **This turns the missing credits into a reliability demonstration.**
4. Repeat the medium prompt: saved answer at $0.
5. Dashboard: explain the saving honestly.

**Backups:** warm up by running each prompt once beforehand; keep the screenshots ready; carry a phone hotspot. If the internet fails while the app is running, Llama can still answer English prompts. Gemini's free tier has a daily limit, so do not use it up while rehearsing on the day.

## 15. Similar projects

| Project | Authors or owner | What it is | Difference from IntelliRoute |
|---|---|---|---|
| [RouteLLM](https://github.com/lm-sys/RouteLLM) | LMSYS; Ong et al. | Open-source framework for strong/weak routing | Two models; trained on preference data. Our Phase-I reference project |
| [FrugalGPT](https://github.com/stanford-futuredata/FrugalGPT) | Stanford; Chen, Zaharia, Zou | Cascade with a learned scorer | Calls models in sequence; we decide before calling |
| [AutoMix](https://github.com/automix-llm/automix) | Aggarwal, Madaan et al. | Self-checking with escalation | Automatic check; ours relies on the user |
| [RouterBench](https://github.com/withmartian/routerbench) | Martian; Hu et al. | Benchmark for routers | A way to evaluate, not a router |
| [LiteLLM](https://github.com/BerriAI/litellm) | BerriAI | One interface to many providers, with fallback and cost tracking | A mature gateway; not centred on prompt difficulty |
| [OpenRouter](https://openrouter.ai/docs) | OpenRouter | Hosted access to many models | Commercial and hosted; we run locally |
| [Semantic Router](https://github.com/aurelio-labs/semantic-router) | Aurelio Labs | Embedding-based routing by topic | Routes by meaning, not by difficulty and cost |
| [GPTCache](https://github.com/zilliztech/GPTCache) | Zilliz | Semantic cache for LLM apps | Cache only |
| [Not Diamond](https://www.notdiamond.ai/) | Not Diamond | Commercial model router | Closed service |

All links opened successfully on 15 December 2026. We did not install or test these projects. We did not copy code from RouteLLM; the development instructions asked that the repository not even be opened at the start, and the saved history shows no later use of its code.

## 16. AI tools, SDGs and programme outcomes

### 16.1 AI tools used

| Tool | Used for |
|---|---|
| Claude Code (Claude Opus 5.5) in the Antigravity IDE | Writing the application code, tests, datasets and documentation from the team's instructions; debugging; this document |
| Gemini 3.5 Flash-Lite, Llama 3.2 3B | Answering prompts inside the application |
| GPT-4o, GPT-4o-mini | Integrated, but no successful answer yet |
| Sarvam AI | Integrated for speech and translation; not yet run live |
| BGE-small, MiniLM | Pretrained embedding models |

**Team contribution:** the problem, literature survey, objectives, feature list, choice of providers, review of results, the rejection of the first classifier, and the design direction of the interface. Check your department's rules and include an AI-use statement. Suggested wording:

> *The implementation was developed with the assistance of Claude Code (Anthropic). The team defined the requirements, directed the design, reviewed the outputs and takes responsibility for the final work.*

Include that statement only if it is true for every member. Each person should be able to explain the code they present.

### 16.2 Sustainable Development Goals

| SDG | Link | Evidence today |
|---|---|---|
| **SDG 9** Industry, innovation and infrastructure | Better use of existing AI models | Working multi-model router |
| **SDG 12** Responsible consumption and production | Fewer calls to large models; reuse of answers | Cache and routing work; resource saving not measured |
| **SDG 13** Climate action | Less computation may mean less energy | **Not measured.** Present as a potential benefit |

SDG 13 is in the Phase-I report but not in the Phase-I slides. SDG 10, reduced inequalities, could be added for Indian-language access once voice and translation are shown working.

### 16.3 Programme outcomes

| PO | How the project meets it |
|---|---|
| PO1 Engineering knowledge | Machine learning, probability, APIs and databases |
| PO2 Problem analysis | Cost and quality trade-off; gaps G1–G6 |
| PO3 Design and development | Layered design, scoring function, fallback and escalation |
| PO4 Investigations | Eight-model comparison, ablation, cost simulation, routing-delay diagnosis |
| PO5 Tool usage | FastAPI, React, scikit-learn, sentence-transformers, Ollama |
| PO6 Engineer and the world | Lower cost of access; Indian languages |
| PO7 Ethics | Visible reasons and costs, local option, honest reporting of limits |

PO numbers follow the Phase-I report. For teamwork, communication and project management outcomes, confirm the numbering with your guide.

## 17. Missing evidence and inconsistencies

Fix or explain these before submission. No application code was changed while preparing this document.

### 17.1 Missing evidence

| # | Missing | Effect | What to do |
|---|---|---|---|
| M1 | GPT-4o and GPT-4o-mini answers | O2 and O3 cannot be measured | Add OpenAI credit; run 12.9 |
| M2 | Answer-quality scores | "Quality-aware" rests on assumptions | Same benchmark |
| M3 | Live voice and translation | Features 2–4 unproven in use | Add a Sarvam key; capture S19 |
| M4 | A completed live escalation | Only tested automatically | Capture S11 |
| M5 | Human-checked labels | Accuracy may be challenged | Two members label 50 prompts separately and report agreement |
| M6 | Systematic failure test | O4 cannot be claimed | Simulate 50 or more failures |
| M7 | Source of the quality priors | Examiners may ask | The code says "public benchmark standings and model sizes", but no source was recorded. Say they are assumptions |

### 17.2 Inconsistencies

| # | Where | Issue | Suggested fix |
|---|---|---|---|
| I1 | README, `training.py` | Test data described as hand-written, partly "by the team" | Correct the wording as in 12.2 |
| I2 | `training.py`, `train_classifier.py`, `generate_training_prompts.py` | Comments refer to Gemini-generated data and a file `generated_prompts.csv` that does not exist | Correct the comments |
| I3 | `.env.example` | Mentions a Streamlit frontend | Change to React |
| I4 | README | "All 14 features" hides that escalation is user-driven and that voice is untested live | Add a note |
| I5 | `Database.latency_stats()` | Saved answers (about 0.6 ms) count as model calls, making Gemini look faster: 3.15 s instead of 3.94 s for Medium | Exclude saved answers |
| I6 | Registry | Speed and answer-length assumptions differ from logged values | Recalibrate |
| I7 | Analytics | The "escalation rate" also counts a user simply re-sending after a failure. The 4% shown is one such case, not a real escalation | Count escalations only |
| I8 | GitHub | The "best fit" notice and its two tests are only on the laptop, not pushed. A fresh clone has 64 tests, not 66 | Commit and push |
| I9 | Phase-I report | Cites [1]–[12], but no reference list was found in the text of the PDF | Add the full list |
| I10 | Phase-I report and slides | Reference numbers differ: RouteLLM is [2] in one and [4] in the other | Use the numbering in section 20 |
| I11 | Phase-I titles | The slides use a different project title from the report | Use the report title |
| I12 | Phase-I report | Cites "Wang et al." on edge LLMs with no details; the slides do not list it. We could not identify the paper | Find the original, or use [39] |
| I13 | Objectives | "Quality check" and "auto-escalation" are presented as features | Mark as partly done |
| I14 | O6 | Model calls are all logged, but a prompt that fails *during analysis* is not stored | Say "all model calls" |

## 18. Conclusion and future scope

### 18.1 Conclusion

IntelliRoute shows that prompt difficulty can be predicted quickly and used to choose between local and cloud models. The selected classifier reached 94.7% accuracy on 225 held-out synthetic prompts, above the 80% target, and rated no hard prompt as easy. The system combines that prediction with cost and speed in one visible score, continues working when a provider fails, reuses earlier answers, and records what each call costs.

The estimated saving depends on the workload: 29–34% on an even mix, and more than 40% when hard prompts are fewer than about a quarter of requests. Our own log also corrected our assumptions: the local model is free but slow on a laptop, and a network setting was responsible for most of the routing delay. The main open question is whether routed answers keep at least 90% of GPT-4o's quality. Answering it needs the benchmark described in section 12.9.

### 18.2 Future scope [PROPOSED]

**Next, to complete the Phase-I plan**
1. Run the GPT-4o comparison and report quality retention.
2. Add the automatic judge with escalation below 7 out of 10.
3. Recalibrate quality, speed and answer length from logged data.

**Later**

4. Retrain on real prompts with agreed human labels.
5. Learn the routing from user ratings, as RouteLLM does from preferences.
6. Consider subject as well as difficulty.
7. Support follow-up questions and the user's own documents.
8. Add accounts, rate limits and cloud deployment.
9. Detect sensitive prompts and keep them on the local model.

## 19. Viva questions

### 19.1 Project and motivation

**1. What is IntelliRoute in one sentence?**
A router that judges how hard a prompt is and recommends the model that gives good enough quality at the best balance of cost and speed.

**2. How is it different from a chatbot with a model menu?**
The system makes the choice, shows its reasons, recovers from failures and tracks the cost. The menu is only an override.

**3. What is new here?**
The techniques are known. Our contribution is combining them in one working system, with a decision rule that avoids sending hard prompts to weak models.

**4. How does it differ from RouteLLM?**
RouteLLM learns from human preferences to choose between one strong and one weak model. We classify into three levels and score four models on quality, cost and speed. We have not compared their performance.

### 19.2 Classifier

**5. Why not use an LLM to classify the prompt?**
It would add cost and delay to every request. Ours runs locally, with a median of about 0.1 s in use.

**6. Why embeddings instead of TF-IDF?**
TF-IDF matches words. Embeddings capture meaning. On test set A, the selected model scored 94.7% against 91.6% for TF-IDF.

**7. Is the MLP significantly better than Logistic Regression?**
Not clearly. With BGE, the scores were 0.973 and 0.967, and the gap is within the variation between folds. We chose the highest mean.

**8. Why nested cross-validation?**
To avoid tuning and scoring on the same data, which gives results that look better than they are.

**9. Why accept lower accuracy with the cost matrix?**
Accuracy treats all mistakes as equal. We lost about one point of accuracy and removed the single case where a hard prompt was rated Low.

**10. Who made the dataset? Is 94.7% realistic?**
The prompts were written with an AI assistant under a fixed rubric. Test prompts were kept apart from training, but real traffic may be harder. Human-labelled real prompts are our next step.

**11. Is this data leakage, since the final model was trained on test set A?**
No. The 94.7% was measured before that retraining. For the final model we quote only test set B, which it never saw.

### 19.3 Routing

**12. Explain the scoring formula.**
Quality raises the score; cost and delay lower it. The weights come from the user's setting. Only models above the quality bar can be chosen.

**13. Where do the quality values come from?**
They are starting assumptions set by judgement. They should be replaced with measured scores.

**14. Why use a logarithm for cost?**
Costs range from zero to about a cent. On a plain scale, every model except GPT-4o would look nearly free.

**15. Why is Gemini chosen over the cheaper GPT-4o-mini?**
In Balanced mode Gemini is assumed to be faster, and it wins by a very small margin. Lowest cost picks GPT-4o-mini.

**16. Why does an easy prompt sometimes go to GPT-4o-mini instead of free Llama?**
The router learned that Llama takes about 21 s on this laptop. In Balanced mode that delay outweighs the cost saving. Lowest cost still picks Llama.

**17. What happens when a model fails?**
Temporary errors are retried twice. Account errors block the model for 10 minutes. Either way, the request moves to another model and the failure is logged.

**18. Is escalation automatic?**
No. The user clicks "Not satisfied". An automatic judge is proposed.

### 19.4 Cost and results

**19. How much money does it save?**
An estimated 29–34% against GPT-4o alone on an even mix, and more when easy prompts dominate. It is an estimate, because we had no OpenAI credits.

**20. The dashboard says 78%. Why not claim that?**
GPT-4o was offline, so hard prompts went to a cheaper model. The figure is correct arithmetic but not a fair test of the design.

**21. Why not just use GPT-4o-mini for everything?**
If cost is all that matters, that is cheaper. Under our quality assumptions, about a third of the test prompts would then fall below the bar. Whether that holds in practice needs measuring.

**22. Did you meet all your objectives?**
Classification, caching, user preferences and logging of model calls: yes. Cost depends on traffic. Quality was not measured. Routing speed missed the target by default, and we know the cause and the fix.

**23. Why is a local model free if it uses electricity?**
There is no API charge. Electricity and hardware are not counted, and we state that.

### 19.5 Engineering

**24. Why FastAPI, SQLite and React?**
FastAPI checks input and documents itself. SQLite needs no server. React gave us the page flow that Streamlit could not.

**25. How does the semantic cache avoid wrong answers?**
It needs 97% similarity and identical numbers, skips rejected answers, expires after seven days, and lets the user decline.

**26. Are prompts private?**
They are stored in a local file. Prompts sent to cloud models leave the laptop. Choosing Llama keeps an English prompt local.

**27. Is it ready for production?**
No. It is a single-user prototype with no login or rate limits.

**28. How did you use AI tools?**
We used Claude Code to write much of the code from our requirements, and we reviewed and directed it. Our prompt history is documented.

**29. How were the 66 tests done without credits?**
The providers are simulated, so the tests check our logic at no cost.

**30. What would you do with one more month?**
Run the quality benchmark, build the judge, and retrain on real prompts.

## 20. References

Papers [1]–[39] were checked on 15 December 2026 against arXiv, Crossref or the journal's site, except where marked †. Use the same numbers in the report and the PPT.

### Routing and efficient LLM use

[1] L. Chen, M. Zaharia, and J. Zou, "FrugalGPT: How to use large language models while reducing cost and improving performance," arXiv:2305.05176, 2023.

[2] D. Ding et al., "Hybrid LLM: Cost-efficient and quality-aware query routing," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2024, arXiv:2404.14618.

[3] P. Aggarwal et al., "AutoMix: Automatically mixing language models," in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2024, arXiv:2310.12963.

[4] I. Ong et al., "RouteLLM: Learning to route LLMs with preference data," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2025, arXiv:2406.18665. †

[5] D. B. Piskala, V. Raajaa, S. Mishra, and B. Bozza, "OptiRoute: Dynamic LLM routing and selection based on user preferences: Balancing performance, cost, and ethics," *Int. J. Comput. Appl.*, vol. 186, no. 51, pp. 1–7, Nov. 2024, doi: 10.5120/ijca2024924172.

[6] C. Varangot-Reille, C. Bouvard, A. Gourru, M. Ciancone, M. Schaeffer, and F. Jacquenet, "Doing more with less: A survey on routing strategies for resource optimisation in large language model-based systems," arXiv:2502.00409, 2025.

[7] Y. Moslem and J. D. Kelleher, "Dynamic model routing and cascading for efficient LLM inference: A survey," *Trans. Mach. Learn. Res.*, 2026, arXiv:2603.04445.

[8] Z. Wan et al., "Efficient large language models: A survey," *Trans. Mach. Learn. Res.*, 2024, arXiv:2312.03863.

[9] Y. Liu et al., "Understanding LLMs: A comprehensive overview from training to inference," *Neurocomputing*, vol. 620, Art. no. 129190, Mar. 2025, doi: 10.1016/j.neucom.2024.129190.

[10] M. Fadel Argerich and M. Patiño-Martínez, "Measuring and improving the energy efficiency of large language models inference," *IEEE Access*, vol. 12, pp. 80194–80207, 2024, doi: 10.1109/ACCESS.2024.3409745.

[11] R. Gong et al., "A survey of low-bit large language models: Basics, systems, and algorithms," *Neural Netw.*, vol. 192, Art. no. 107856, Dec. 2025, doi: 10.1016/j.neunet.2025.107856.

[12] Y. C. Kim et al., "Accelerating language giants: A survey of optimization strategies for LLM inference on hardware platforms," *J. Syst. Archit.*, vol. 172, Art. no. 103690, Mar. 2026, doi: 10.1016/j.sysarc.2026.103690.

[13] Q. J. Hu et al., "RouterBench: A benchmark for multi-LLM routing system," arXiv:2403.12031, 2024.

[14] T. Shnitzer et al., "Large language model routing with benchmark datasets," arXiv:2309.15789, 2023.

[15] K. Lu et al., "Routing to the expert: Efficient reward-guided ensemble of large language models," arXiv:2311.08692, 2023.

[16] J. Dekoninck, M. Baader, and M. Vechev, "A unified approach to routing and cascading for LLMs," arXiv:2410.10347, 2024.

[17] X. Wang et al., "MixLLM: Dynamic routing in mixed large language models," in *Proc. NAACL*, 2025, arXiv:2502.18482.

[18] D. Jiang, X. Ren, and B. Y. Lin, "LLM-Blender: Ensembling large language models with pairwise ranking and generative fusion," in *Proc. 61st Annu. Meeting Assoc. Comput. Linguist. (ACL)*, 2023, pp. 14165–14178, doi: 10.18653/v1/2023.acl-long.792.

[19] S. N. Hari and M. Thomson, "Tryage: Real-time, intelligent routing of user prompts to large language models," arXiv:2308.11601, 2023.

[20] A. Shafran, R. Schuster, T. Ristenpart, and V. Shmatikov, "Rerouting LLM routers," arXiv:2501.01818, 2025.

[21] F. Bang, "GPTCache: An open-source semantic cache for LLM applications enabling faster answers and cost savings," in *Proc. 3rd Workshop Nat. Lang. Process. Open Source Softw. (NLP-OSS)*, 2023, pp. 212–218, doi: 10.18653/v1/2023.nlposs-1.24.

[22] S. Regmi and C. P. Pun, "GPT semantic cache: Reducing LLM costs and latency via semantic embedding caching," arXiv:2411.05276, 2024.

### Methods and models

[23] N. Reimers and I. Gurevych, "Sentence-BERT: Sentence embeddings using Siamese BERT-networks," in *Proc. EMNLP-IJCNLP*, 2019, pp. 3980–3990, doi: 10.18653/v1/D19-1410.

[24] S. Xiao et al., "C-Pack: Packed resources for general Chinese embeddings," in *Proc. 47th Int. ACM SIGIR Conf.*, 2024, pp. 641–649, doi: 10.1145/3626772.3657878. *(The paper behind the BGE models.)*

[25] W. Wang et al., "MiniLM: Deep self-attention distillation for task-agnostic compression of pre-trained transformers," arXiv:2002.10957, 2020.

[26] J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, "BERT: Pre-training of deep bidirectional transformers for language understanding," arXiv:1810.04805, 2018.

[27] A. Vaswani et al., "Attention is all you need," arXiv:1706.03762, 2017.

[28] D. E. Rumelhart, G. E. Hinton, and R. J. Williams, "Learning representations by back-propagating errors," *Nature*, vol. 323, pp. 533–536, Oct. 1986, doi: 10.1038/323533a0.

[29] C. Cortes and V. Vapnik, "Support-vector networks," *Mach. Learn.*, vol. 20, no. 3, pp. 273–297, 1995, doi: 10.1007/BF00994018.

[30] G. Salton and C. Buckley, "Term-weighting approaches in automatic text retrieval," *Inf. Process. Manage.*, vol. 24, no. 5, pp. 513–523, 1988, doi: 10.1016/0306-4573(88)90021-0.

[31] S. Varma and R. Simon, "Bias in error estimation when using cross-validation for model selection," *BMC Bioinf.*, vol. 7, Art. no. 91, 2006, doi: 10.1186/1471-2105-7-91.

[32] G. C. Cawley and N. L. C. Talbot, "On over-fitting in model selection and subsequent selection bias in performance evaluation," *J. Mach. Learn. Res.*, vol. 11, pp. 2079–2107, 2010.

[33] F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *J. Mach. Learn. Res.*, vol. 12, pp. 2825–2830, 2011.

[34] C. Elkan, "The foundations of cost-sensitive learning," in *Proc. 17th Int. Joint Conf. Artif. Intell. (IJCAI)*, 2001, pp. 973–978. †

[35] L. Zheng et al., "Judging LLM-as-a-judge with MT-Bench and Chatbot Arena," in *Proc. NeurIPS Datasets and Benchmarks Track*, 2023, arXiv:2306.05685.

[36] A. Grattafiori et al., "The Llama 3 herd of models," arXiv:2407.21783, 2024.

[37] OpenAI, "GPT-4o system card," arXiv:2410.21276, 2024.

### Related background

[38] H. Pei et al., "LLM-based cost-aware task scheduling for cloud computing systems," *J. Cloud Comput.*, vol. 14, Dec. 2025, doi: 10.1186/s13677-025-00822-0. *(Likely the "Pei et al." cited in the Phase-I report; please confirm.)*

[39] Y. Zheng, Y. Chen, B. Qian, X. Shi, Y. Shu, and J. Chen, "A review on edge large language models: Design, execution, and applications," *ACM Comput. Surv.*, vol. 57, no. 8, pp. 1–35, Mar. 2025, doi: 10.1145/3719664.

† We could not confirm every detail. For [4], arXiv confirms the paper, and the ICLR 2025 venue comes from our Phase-I slides. [34] is a well-known paper that our search did not return. Check both before submission.

### Official documentation and websites

All accessed 15 December 2026.

[40] FastAPI, "FastAPI documentation." [Online]. Available: https://fastapi.tiangolo.com/

[41] Meta Open Source, "React documentation." [Online]. Available: https://react.dev/

[42] Vite, "Vite documentation." [Online]. Available: https://vite.dev/

[43] Tailwind Labs, "Tailwind CSS." [Online]. Available: https://tailwindcss.com/

[44] scikit-learn, "Neural network models (supervised)." [Online]. Available: https://scikit-learn.org/stable/modules/neural_networks_supervised.html

[45] "Sentence Transformers documentation." [Online]. Available: https://www.sbert.net/

[46] BAAI, "bge-small-en-v1.5." Hugging Face. [Online]. Available: https://huggingface.co/BAAI/bge-small-en-v1.5

[47] Ollama, "Llama 3.2." [Online]. Available: https://ollama.com/library/llama3.2

[48] OpenAI, "API pricing." [Online]. Available: https://developers.openai.com/api/docs/pricing

[49] Google, "Gemini API pricing." [Online]. Available: https://ai.google.dev/gemini-api/docs/pricing

[50] Sarvam AI, "Sarvam AI documentation." [Online]. Available: https://docs.sarvam.ai/

[51] SQLite, "SQLite documentation." [Online]. Available: https://www.sqlite.org/docs.html

[52] pytest, "pytest documentation." [Online]. Available: https://docs.pytest.org/

[53] LMSYS, "RouteLLM." GitHub. [Online]. Available: https://github.com/lm-sys/RouteLLM

[54] BerriAI, "LiteLLM." GitHub. [Online]. Available: https://github.com/BerriAI/litellm

[55] United Nations, "The 17 goals." [Online]. Available: https://sdgs.un.org/goals

## Appendix: source files for this document

| Evidence | Location |
|---|---|
| Classifier results | `artifacts/classifier_metrics.json` |
| Test output | `Review_II_Reference/evidence/pytest_output.txt` |
| Cost simulation | `Review_II_Reference/evidence/cost_simulation.py` and `.txt` |
| Routing delay check | `Review_II_Reference/evidence/ollama_address_check.py` and `.txt` |
| Usage log, without prompt text | `Review_II_Reference/evidence/request_log_anonymised.csv` |
| Diagrams | `Review_II_Reference/diagrams/` |
| Phase-I report, slides, circular | Team's own copies |
