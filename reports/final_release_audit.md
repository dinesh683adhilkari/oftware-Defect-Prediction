# Final Release Audit

**Audit date:** 2026-10-09
**Scope:** release readiness, research-integrity verification and submission
preparation for the existing project. No new experiment was designed or run.
**Baseline:** clean working tree at commit `951cb8a` ("backend started").

This audit re-verified previously reported results rather than assuming them,
fingerprinted every frozen artefact before and after the checks, and
investigated the Phase 11 provenance discrepancy that a prior review had
flagged. One material finding emerged that was **not** previously reported; it
is in §9 and it shapes the verdict.

---

## 1. Current project status

| Layer | State |
|---|---|
| Research (Phases 1-11) | complete and frozen |
| Frozen final models | 5 random forests, one per project, hash-verified |
| Backend (FastAPI) | 6 endpoints, verified over HTTP and in-process |
| Frontend (React/Vite/TS) | 5 pages, 50 tests, production build clean |
| Documentation | root README brought up to date (was stale at Phase 3) |
| Source-code metric extraction | deliberately **not** implemented |

One model family — random forest — was selected globally by pooled
out-of-fold average precision over 12,103 observations (Decision 15), then
fitted per project with a per-project threshold fitted on training data under
the MCC-maximising policy.

---

## 2. Files created or modified by this task

| File | Change | Why |
|---|---|---|
| `README.md` | modified (+412 / -43) | sections 7-14, 16, 17, 18 and 19 were stale or marked *PENDING* while Phases 4-11 were in fact complete |
| `app/frontend/src/test/navigation.test.tsx` | **new** (12 tests) | navigation and accessibility basics were untested |
| `reports/final_release_audit.md` | **new** (this file) | Phase F deliverable; no prior audit report existed |

Nothing else was created, modified or deleted. No dependency was installed. No
commit was made.

### What was corrected in the README

The status banner declared *"Phases 1-3 of 15 complete ... No model has been
trained and no result is reported anywhere in this repository."* That was
materially false and was the single most misleading statement in the project.
Sections 7-14 were all placeholder text; the pipeline command table marked
Phases 4-13 as *PENDING*; §6 described "seven decisions" when fifteen are
frozen in `src/sdp/policy.py`; §16 and §17 (API and frontend instructions) were
empty.

Every figure newly written into the README was read back out of the artefacts
and checked. Two errors in my own first draft were caught this way and fixed:
a mis-ordered model table (XGBoost above HistGradientBoosting) and a prevalence
range given as 6.8-20.5% when the measured maximum is 20.95%.

---

## 3. Pre-existing uncommitted changes preserved

**None existed.** `git status --porcelain` was empty at the start of this task:
all prior work, including the frontend and the three previously-untracked
research files (`experiments/final/final_audit_manifest.json` and two
`reports/tables/final_rf_feature_importance_*.csv`), had been committed in
`951cb8a` and `86cb8f7`.

Two items were therefore preserved by leaving them alone rather than by
reconciling them:

- `final_audit_manifest.json` — not authored by this task, and central to §9.
- A stray root file named `e 11 output protection"` (16 KB, 1 Oct), which looks
  like a shell-quoting accident from an earlier phase. **Not touched.** It is
  untracked and harmless; deleting it is the user's call.

---

## 4. Test results

| Suite | Command | Result | Exit |
|---|---|---|---|
| Full Python suite | `pytest -q` | **522 passed**, 10 warnings, 14m 33s | **0** |
| Backend + research routes | `pytest -q tests/test_app_backend.py tests/test_app_research_routes.py` | 55 passed | 0 |
| Frontend | `npm test` (Vitest) | **50 passed** (3 files) | 0 |
| Application verification | ad-hoc, 125 assertions | **125 passed, 0 failed** | 0 |

Zero failures and zero errors across all four. The 522-test count is unchanged
from the previously reported figure, which is correct: this task added only a
*frontend* test file, taking the Vitest count from 38 to 50.

The 10 Python warnings are all pre-existing library noise, none from this work:
`starlette`/`fastapi` httpx-testclient deprecations (2), `shap` matplotlib
`set_over`/`set_under` pending deprecations raised merely by importing shap in
`test_environment.py` (2), and six `sklearn` warnings raised deliberately
inside `test_metrics.py::test_a_single_class_fold_yields_nan_rather_than_raising`,
which feeds a single-class fold on purpose.

**No test was weakened, skipped, deleted or rewritten to obtain a green
result.** No frozen artefact was altered to make a check pass.

### One assertion of mine was wrong and was corrected

The inference-equivalence check initially demanded that the HTTP score be
**bit-identical** to a direct call on the same fitted pipeline. Four of ten
comparisons failed by 1-2 ULPs. Investigation (§6) showed this is
RandomForest's parallel per-tree probability averaging: the reduction order is
not fixed, so the last bit of the mean varies between calls. The criterion was
corrected to numerical equivalence within 1e-12 plus an identical decision.
This is the same correction the project previously had to make to a Phase 6
byte-identity check. The application was not changed.

---

## 5. Production build and type-check

| Check | Command | Result |
|---|---|---|
| TypeScript | `npx tsc --noEmit` | clean, exit 0 |
| Production build | `npm run build` | succeeds, exit 0, **no warnings** |

Bundle: `index` 360.93 kB (114.98 kB gzip), `charts` 366.86 kB (107.48 kB gzip)
loaded on demand, plus two small route chunks and 17.54 kB CSS. Recharts is
code-split out of the prediction path.

---

## 6. Dataset-by-dataset prediction smoke test

One **synthetic** metric vector, internally consistent with the published
Halstead identities and McCabe bounds, scored against all five frozen models
over real HTTP:

| Project | Score | Threshold | Decision | Margin |
|---|---|---|---|---|
| CM1 | 0.052769 | 0.278164 | Non-defective | 0.225395 |
| JM1 | 0.229298 | 0.322763 | Non-defective | 0.093464 |
| KC1 | 0.453795 | 0.256136 | **Defective** | 0.197659 |
| KC2 | 0.370290 | 0.549911 | Non-defective | 0.179621 |
| PC1 | 0.055146 | 0.431221 | Non-defective | 0.376075 |

These values exercise the software. **They say nothing about real-world
defectiveness** and the vector corresponds to no module in any dataset.

Every threshold equalled the frozen value in `final_thresholds.csv` exactly,
and every decision equalled `score >= threshold`.

### Inference equivalence

For two different synthetic vectors across all five projects (10 comparisons),
the HTTP response agreed with a direct call to the already-fitted pipeline:
6 exactly, 4 within 2.22e-16. All 10 produced identical decisions.

### Score reproducibility — measured, and worth knowing

Scoring one identical input 20 times on one loaded pipeline:

| Project | Distinct values | Spread | ULPs | Margin to threshold | Could flip? |
|---|---|---|---|---|---|
| CM1 | 1 | 0 | 0 | 0.225 | no |
| JM1 | 2 | 2.78e-17 | 1 | 0.093 | no |
| KC1 | 3 | 2.22e-16 | 4 | 0.198 | no |
| KC2 | 3 | 1.11e-16 | 2 | 0.180 | no |
| PC1 | 4 | 3.47e-17 | 5 | 0.376 | no |

Scores are reproducible to ~1e-16 but **not** bit-identical, because the forest
averages per-tree probabilities in parallel. The smallest decision margin is
0.093 — about 10^14 times the largest spread — so no reported decision is at
risk. This is estimator behaviour, not an application defect.

---

## 7. Browser / visual verification status

**No browser automation was available in this session.** No visual check was
performed, and no screenshot was captured. `WebFetch` explicitly fails on
localhost and no browser MCP tool is present. Nothing in this audit should be
read as a claim that the rendered pages were looked at.

### What *was* verified without a browser

- Both dev servers start; the Vite proxy forwards `/api/*` to the backend;
  `GET /` and all four SPA deep links (`/predict`, `/performance`,
  `/explainability`, `/methodology`) return 200.
- 50 jsdom tests assert rendered DOM content across all five pages: all 21
  fields present with correct names and descriptions, dataset selection,
  validation, loading/success/empty/error/retry states, real backend values
  displayed, no fabricated predictions.
- 12 new tests assert navigation between pages, `aria-current="page"` on the
  active link, a working skip link, a programmatic label on each of the 21
  inputs, `aria-describedby` switching from description to error, keyboard-only
  submission, live-region announcements, and a single `h1` per page.
- The chart palette was run through a colour-vision-deficiency validator in
  both light and dark modes: all six checks pass (worst adjacent CVD ΔE 24.7
  light / 26.8 dark, against a ≥8 target).

### Remaining manual checks (require a human with a browser)

1. Open each of the five pages and confirm layout at desktop width.
2. Narrow to ~375 px and confirm tables scroll horizontally rather than
   overflowing, and that no chart label collides.
3. Confirm the dark/light toggle produces readable text on both surfaces.
4. Open DevTools → Console and Network; confirm no errors or failed requests.
5. Tab through the prediction form end to end and confirm the focus ring is
   visible throughout.
6. Confirm the 21-field form is usable in practice (field order, tab order).
7. Confirm the SHAP chart is legible with all 21 category labels on the y-axis.

### Screenshot checklist for the thesis and demonstration

Capture at a consistent window width (1440 px suggested), light theme unless
noted:

| # | Page / state | What it evidences |
|---|---|---|
| 1 | Dashboard, full page | service health, five projects, selected family, 21 features |
| 2 | Dashboard, "Supported projects" table | per-project training rows and frozen thresholds |
| 3 | Prediction page, empty form (top) | the dataset selector and the research-grade caveat banner |
| 4 | Prediction page, all four metric groups | that all 21 canonical metrics are collected, with descriptions |
| 5 | Prediction page, one info tooltip open | per-metric definitions are surfaced |
| 6 | Prediction page, validation errors shown | malformed input cannot produce a prediction |
| 7 | Prediction page, successful result card | score, threshold, margin, decision, model, dataset |
| 8 | Prediction page, "Metrics the model received" expanded | the exact vector that was scored |
| 9 | Prediction page, backend-unavailable error | graceful degradation, no stack trace |
| 10 | Performance page, held-out banner + AP chart | AP against prevalence per project |
| 11 | Performance page, results table | the full held-out metric table |
| 12 | Performance page, one per-project card | confusion matrix and operating points |
| 13 | Performance page, global selection chart + table | six families compared, random forest selected |
| 14 | Explainability page, SHAP chart for CM1 | global importance, with the training-partition label visible |
| 15 | Explainability page, provenance block | explainer, SHAP version, `test_evaluated: no` |
| 16 | Methodology page, limitations section | the metric-reproducibility limitation in the product itself |
| 17 | `http://127.0.0.1:8000/docs` | the OpenAPI contract |
| 18 | Dark theme, any one page | theming works (optional) |

For the live demonstration, a safe order is: Dashboard → Methodology
(limitations) → Prediction (synthetic example) → Performance → Explainability.
State explicitly during the demo that the prediction is a software
demonstration and the Performance page holds the experimental results.

---

## 8. Frozen artefact integrity

**982 files** across `experiments/oof*`, `experiments/explainability`,
`experiments/final`, `experiments/results`, `data/raw`, `reports/tables`,
`src/sdp` and `scripts` were fingerprinted (SHA-256 + size + mtime) before any
check ran, and compared again afterwards.

**Result after every check in this audit, including the full 522-test suite:**

```
files fingerprinted before : 982
files fingerprinted after  : 982

CONTENT CHANGED (sha256 or size) : 0
TOUCHED (mtime only, same bytes) : 0
ADDED                            : 0
REMOVED                          : 0

-> frozen artefacts byte-identical and untouched: True
```

Not one of the 982 files changed content, and not one had its modification
time altered — so nothing was even rewritten with identical bytes.

Directory counts, re-verified after all checks:

| Directory | Files |
|---|---|
| `experiments/oof` | 340 |
| `experiments/oof_tuned` | 70 |
| `experiments/oof_feature_selection` | 120 |
| `experiments/oof_cross_project` | 240 |
| `experiments/explainability` | 60 |
| `experiments/final/models` | 5 |

**Independent hash cross-check.** All 10 artefact hashes recorded inside
`final_audit_manifest.json` (written 2026-10-08, before this task) match the
live files exactly — the five `.joblib` models, four CSVs and the pre-test
manifest. This is a stronger check than my own before/after comparison because
the expected values were recorded by a different process at a different time.

**Feature contract.** All five pipelines load, each is `impute -> model`, each
reports `n_features_in_ = 21`, and each `feature_names_in_` equals
`sdp.datasets.CANONICAL_FEATURES` in order.

**Selection consistency.** `global_selection_results.csv`,
`final_model_manifest.json` and `final_audit_manifest.json` agree on the
selected family (`random_forest`) and on the pooled AP (0.4556325336340516)
bit-for-bit across all three records.

### What is proven, and what is not

**Proven by execution:** every endpoint answers correctly while `fit`,
`fit_transform` and `partial_fit` are patched to raise on `Pipeline`,
`ImbPipeline`, `RandomForestClassifier` and `SimpleImputer`. Artefact mtimes
and sizes are unchanged across a full endpoint sweep.

**Evidenced by code review, not proven:** that no execution path anywhere could
fit or read test data. `app/backend/research.py` contains no reference to
`average_precision_score`, `matthews_corrcoef`, `roc_auc_score`,
`predict_proba`, `make_split`, `GridSearchCV` or `cross_val_score` (asserted by
test), and no backend module references `X_test`, `y_test` or
`evaluate_on_test` (asserted by test). Static inspection plus targeted dynamic
tests cannot enumerate every path; this is strong evidence, not a proof.

---

## 9. Research-provenance discrepancies

### 9.1 The reported manifest discrepancy — resolved, and intentional

A prior review flagged that `final_test_results.csv` has five rows while
`final_model_manifest.json` reports `test_evaluation_events: 0`. This is
**documented and deliberate**. `final_audit_manifest.json` states:

> `preserved_pre_test_manifest`: `status: preserved_not_overwritten` — "Original
> manifest predates final test evaluation and records test_evaluation_events=0.
> It is intentionally preserved as pre-test provenance."

The audit manifest itself records `test_evaluation_events: 5`,
`datasets_evaluated: [CM1, JM1, KC1, KC2, PC1]`, `gate_opened_utc:
2026-09-30T09:09:07Z` and `test_partition_used_for_selection: false`. The two
manifests are a deliberate pre/post-test provenance pair, not a contradiction.
Mechanically, `write_manifest(..., results=None)` sets that counter to 0, which
is what a `--finalise`-only invocation does.

### 9.2 A finding not previously reported: the served models post-date the evaluation

File modification times establish this sequence on 2026-09-30:

| Time | Event |
|---|---|
| 14:54 | `final_test_results.csv` written — sealed test opened, 5 evaluations |
| 23:19 | `global_selection_results.csv` rewritten — selection re-run |
| 23:20-23:25 | **all five `.joblib` models refit and overwritten** |
| 23:25 | hyperparameters, thresholds and manifest rewritten with `results=None` |

So the five fitted pipelines the application serves today were produced
**about 8.5 hours after** the sealed test partitions were opened. The published
test metrics in `final_test_results.csv` were computed from an **earlier** fit
that no longer exists on disk.

This is the footprint of the stage-overwrite gap in
`scripts/11_select_and_evaluate_final.py` that was identified and fixed in a
later phase: `main()` skipped `preflight()` when a stage flag was given, so a
`--finalise` re-run could overwrite completed Phase 11 outputs. The guard
(`assert_outputs_absent(stages)`) now prevents exactly this, but these files
predate it.

**How much does it matter?** The only question answerable without reopening the
sealed test is whether the re-run reproduced the same configuration. Measured:

| Comparison | Result |
|---|---|
| Hyperparameters (all 5 projects) | **identical** |
| Training partition sizes and positive counts | **identical** |
| Thresholds, 4 of 5 projects | **bit-identical** |
| Threshold, KC1 | differs by **2 ULPs** (1.11e-16 absolute, 4.3e-16 relative) |
| Selected family and pooled AP | **bit-identical** across all three records |

The KC1 delta is the same order as the measured score spread in §6 and has the
same cause. Nothing methodological differs.

**Assessment.** This is a provenance and documentation defect, not a
methodological violation:

- Selection used pooled out-of-fold predictions only; the audit manifest
  records `test_partition_used_for_selection: false`.
- Hyperparameters came from frozen Phase 7 inner-CV, not from test data.
- Thresholds are fitted on training inner-OOF.
- So no test-derived quantity could have fed back into any choice.

**But it cannot be closed.** Strict equivalence between the evaluated models
and the served models is *strongly supported* — identical configuration,
identical training partitions, thresholds agreeing to within 2 ULPs — and
**not proven**. Proving it would require re-evaluating the current artefacts on
the sealed partitions, which is out of scope and would itself be a second test
evaluation.

**Recommended action: none to the artefacts.** Do not refit, do not
re-evaluate, do not edit any file to reconcile this. State it in the thesis.
The honest form of the claim is:

> The reported held-out metrics were produced by the Phase 11 evaluation of
> 2026-09-30. The fitted artefacts distributed with this repository were
> regenerated by a later invocation of the same deterministic, seed-fixed
> pipeline; they carry identical hyperparameters and identical training
> partitions, and their thresholds agree with the evaluated ones to within
> 2 units in the last place.

### 9.3 Minor observations

- `experiments/configs/` is empty. Harmless; nothing references it.
- `models/` (referenced in the older README layout) is empty; the real
  artefacts live in `experiments/final/models/`. The README layout section was
  updated accordingly.
- `ruff` is configured in `pyproject.toml` but is **not installed** in the
  virtual environment, so lint was not run. The environment was deliberately
  left unmodified.

---

## 10. Security and deployment-readiness limitations

**No deployment configuration exists.** There is no Dockerfile, compose file,
Procfile or deployment documentation anywhere in the repository, so there was
nothing to audit. Nothing was deployed, and no cloud credential was added.

**Secret hygiene: clean.** No `.env`, key, certificate or credential is tracked
by git. `app/frontend/.gitignore` excludes `.env` and `.env.local`.

**The current configuration is local-development only.** Four things make it
unsuitable for public exposure as-is:

| Item | Current state | Needed before any public deployment |
|---|---|---|
| CORS | allows `localhost`/`127.0.0.1` on ports 3000 and 5173 only | replace with the real origin; verified that a disallowed origin is rejected with 400 and no `allow-origin` header |
| Bind address | `127.0.0.1` in the documented commands | `0.0.0.0` behind a reverse proxy, never directly |
| `--reload` | in the documented dev command | remove; use a production server process |
| Auth / rate limiting | none | the prediction endpoint is unauthenticated and CPU-bound (76 MB of forests); trivially abusable |

**Model exposure.** The five `.joblib` artefacts total **76 MB** (JM1 alone is
63 MB) and **are tracked in git**. That is appropriate for a research
repository and for examiner reproducibility, but it means publishing this
repository publicly publishes the trained models. If that is not intended, the
repository must stay private — removing them later does not remove them from
history.

**Other notes.** Error responses were probed and leak no stack traces,
filesystem paths or internals; a server-side fault becomes a generic message.
Nothing a user enters is persisted anywhere — the only browser storage is the
theme preference. There is no upload path, since source-code extraction is not
implemented.

### Operational note: orphaned dev servers on Windows

Stopping the `uvicorn` process does **not** release port 8000: a
`multiprocessing` worker spawned when the forests load inherits the listening
socket and keeps serving. Two orphans from a previous session were found and
cleaned up during this audit. To stop the stack cleanly:

```powershell
Get-NetTCPConnection -State Listen -LocalPort 8000,5173 |
  ForEach-Object { Stop-Process -Id $_.OwningProcess -Force }
```

Check with `netstat -ano | findstr ":8000 :5173"` — and note that a socket may
briefly remain listed against a PID that no longer exists.

---

## 11. Exact commands to start and verify

### Start (two terminals, from the repository root)

```powershell
# terminal 1 — API on http://127.0.0.1:8000  (docs at /docs)
python -m uvicorn app.backend.main:app --reload --port 8000

# terminal 2 — UI on http://localhost:5173
cd app\frontend
npm install        # first time only
npm run dev
```

Open **<http://localhost:5173>**. Use `localhost`, not `127.0.0.1` — Vite binds
the hostname, which resolves to IPv6 on Windows. The API loads all five forests
at startup; a request issued during that window may time out.

### Verify

```powershell
# Python: full suite, or just the application layer
pytest -q
pytest -q tests/test_app_backend.py tests/test_app_research_routes.py

# Frontend
cd app\frontend
npm test            # Vitest
npx tsc --noEmit    # type-check
npm run build       # type-check + production build

# Liveness
curl http://127.0.0.1:8000/api/health
```

---

## 12. Remaining actions

| # | Action | Owner | Blocking submission? |
|---|---|---|---|
| 1 | Perform the seven manual browser checks in §7 and capture the 18 screenshots | user | no, but required for the report |
| 2 | Add the §9.2 provenance statement to the thesis methodology chapter | user | **yes, for research integrity** |
| 3 | Decide whether to delete the stray root file `e 11 output protection"` | user | no |
| 4 | Decide whether this repository may be public, given 76 MB of tracked models | user | no |
| 5 | Commit this task's three file changes | user | no |
| 6 | Optionally install `ruff` and lint, if the submission requires it | user | no |

Nothing on this list requires touching a frozen artefact.

---

## 13. Verdict

### READY FOR SUBMISSION WITH DOCUMENTED LIMITATIONS

**Application readiness: verified.** The software does what it claims. 125
targeted assertions, 50 frontend tests and the full Python suite pass; the
production build and type-check are clean; all five models load and serve;
inference through HTTP is equivalent to a direct call on the frozen pipeline;
invalid input is refused; error responses leak nothing; and no code path
exercised in testing fits a model or reads a sealed partition.

**Research/thesis readiness: conditional.** Two things stand between this and
an unqualified "ready", and they are different in kind:

1. **§9.2 is unresolved and unresolvable without a second test evaluation.**
   The served model artefacts post-date the evaluation that produced the
   published metrics. The evidence that they are equivalent is strong but not
   conclusive. This does not invalidate the study — no test-derived quantity
   influenced any choice — but it must be disclosed in the thesis rather than
   left for an examiner to discover from file timestamps. That is action 2
   above, and it is the one genuinely blocking item for research integrity.
2. **No visual verification was performed.** Seven manual checks remain (§7).
   These are unlikely to reveal anything serious, but they were not done, so
   the project is not certified on them.

**Why not "READY FOR LOCAL DEMONSTRATION" only:** that label understates it.
The application is verified well past demonstration quality, and the research
artefacts are hash-verified against an independent record.

**Why not "NOT READY":** nothing is broken, no test fails, no artefact is
corrupt, and the one material discrepancy is a documentation duty rather than a
methodological fault.

**The distinction that matters.** Application readiness is about whether the
software behaves correctly, and it is established here by execution. Research
readiness is about whether every number the thesis reports can be traced to a
protocol that was followed — and that now requires one paragraph of honest
disclosure about §9.2. Write that paragraph and this becomes a defensible
submission.
