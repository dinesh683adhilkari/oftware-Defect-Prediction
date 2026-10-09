# Front end

React + Vite + TypeScript interface to the frozen Phase 11 defect-prediction
models. It is a **client of the research**: it reads the published artefacts
through the FastAPI backend and predicts. It never trains, tunes, re-evaluates,
or writes anything back.

## Running it

Two processes. From the repository root, start the backend:

```bash
python -m uvicorn app.backend.main:app --reload --port 8000
```

Then, from `app/frontend`:

```bash
npm install     # first time only
npm run dev
```

Open <http://localhost:5173>. Use `localhost`, not `127.0.0.1` — Vite binds the
hostname, which resolves to IPv6 on Windows.

The dev server proxies `/api/*` to `http://127.0.0.1:8000`, so no CORS
configuration is needed in development. The backend loads all five models
during startup, which takes a few seconds; the first request made while that is
happening can time out, and a reload fixes it.

To point the app at a backend on a different host, copy `.env.example` to
`.env` and set `VITE_API_BASE_URL`. Left empty, the app uses same-origin
relative paths.

## Scripts

| Command | What it does |
|---|---|
| `npm run dev` | dev server with HMR on port 5173 |
| `npm run build` | type-check, then production build into `dist/` |
| `npm run preview` | serve the production build |
| `npm test` | run the Vitest suite once |
| `npm run test:watch` | Vitest in watch mode |

## Pages

| Route | Source of its numbers |
|---|---|
| `/` | `GET /api/health`, `GET /api/model-info` |
| `/predict` | `POST /api/predict-metrics` — the only page that produces a prediction |
| `/performance` | `GET /api/final-results`, `GET /api/global-selection` |
| `/explainability` | `GET /api/explainability/{dataset}` |
| `/methodology` | static prose, plus `GET /api/model-info` for the live threshold table |

## What the UI must not do

These are enforced by tests in `src/test/`, not just by convention:

- **No fabricated predictions.** A score, label or threshold appears only after
  a successful response. A failed request shows an error and no verdict.
- **A prediction is not a test result.** The prediction page says so explicitly;
  the held-out figures live only on the performance page and are labelled as
  read, not recomputed.
- **Absent means absent.** A metric the artefact does not record renders as an
  em dash, never as `0.000`.
- **No invented explanations.** Phase 10 SHAP values are global and computed on
  training partitions, and the page says both. Per-prediction attribution does
  not exist in the artefacts and is not synthesised.
- **No source-code extraction.** There is no extractor in this application. The
  methodology page explains why that is a scientific decision.
- **No leaked internals.** A 500 becomes a generic message; stack traces and
  filesystem paths never reach the user.

## Design notes

Chart colours come from a validated palette: categorical slots 1 and 2 (blue,
orange) for the one two-series chart, a single blue hue elsewhere. Both light
and dark values were run through a colour-vision-deficiency validator against
their own surface rather than being flipped. Every chart carries a hover
tooltip, a legend when it has two or more series, and a table of the same
numbers beside it, so identity is never conveyed by colour alone.
