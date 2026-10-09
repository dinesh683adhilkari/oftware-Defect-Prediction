/**
 * Typed client for the FastAPI backend.
 *
 * The types below mirror the Pydantic models in `app/backend/schemas.py` and the
 * dict shapes returned by `app/backend/research.py`. Nothing here invents a
 * field: if the backend does not send it, it is optional or absent, and the UI
 * renders a dash rather than a number.
 *
 * Errors are normalised into `ApiError` with a message safe to show a user.
 * FastAPI's 422 body carries the offending input and a `loc` path; those are
 * summarised into readable text. Stack traces and filesystem paths are never
 * surfaced — a 500 becomes a generic message.
 */

/** Empty base URL means same-origin, which the Vite dev proxy forwards. */
const BASE = (import.meta.env.VITE_API_BASE_URL ?? '').replace(/\/$/, '')

export class ApiError extends Error {
  readonly status: number
  /** Field-level problems, when the backend reported a validation error. */
  readonly fields: string[]

  constructor(message: string, status: number, fields: string[] = []) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.fields = fields
  }

  /** True when the backend could not be reached at all. */
  get isOffline(): boolean {
    return this.status === 0
  }
}

export interface FeatureInfo {
  name: string
  position: number
  description: string
}

export interface HealthResponse {
  status: string
  model_family: string
  datasets_available: string[]
  models_loadable: boolean
  n_features: number
}

export interface DatasetInfo {
  dataset: string
  threshold: number
  threshold_policy: string
  threshold_source: string
  hyperparameters: Record<string, unknown>
  n_train: number
  n_defective_train: number
  model_artifact: string
}

export interface ModelInfoResponse {
  model_family: string
  decision: number
  phase: number
  feature_config: string
  duplicate_policy: string
  balancing: string
  n_features: number
  features: FeatureInfo[]
  datasets: DatasetInfo[]
  seed: number
  design_fingerprint: string
}

export interface PredictionResponse {
  dataset: string
  model: string
  prediction: 0 | 1
  label: string
  score: number
  threshold: number
  metrics: Record<string, number>
}

export interface OperatingPoint {
  policy: string
  threshold: number
  positive_rate: number | null
  mcc: number | null
  f1: number | null
  precision: number | null
  recall: number | null
  is_primary: boolean
}

export interface FinalResultRow {
  dataset: string
  model: string
  duplicate_policy: string
  balancing: string
  selected_config: Record<string, unknown>
  n_train: number | null
  n_test: number | null
  n_defective_train: number | null
  n_defective_test: number | null
  test_prevalence: number | null
  threshold_policy: string
  threshold_value: number | null
  threshold_source: string
  metrics: {
    average_precision: number | null
    ap_baseline: number | null
    ap_lift: number | null
    pr_auc_trapezoid: number | null
    roc_auc: number | null
    precision: number | null
    recall: number | null
    f1: number | null
    mcc: number | null
    balanced_accuracy: number | null
    specificity: number | null
    accuracy: number | null
  }
  confusion: { tn: number | null; fp: number | null; fn: number | null; tp: number | null }
  operating_points: OperatingPoint[]
}

export interface FinalResultsResponse {
  evaluation: string
  recomputed: boolean
  model_family: string
  phase: number
  decision: number
  seed: number
  duplicate_policy: string
  feature_config: string
  balancing: string
  design_fingerprint: string
  datasets: FinalResultRow[]
}

export interface SelectionCandidate {
  model: string
  duplicate_policy: string
  balancing: string
  pooled_average_precision: number | null
  n_pooled_observations: number | null
  pooled_prevalence: number | null
  per_dataset: Record<string, { average_precision: number | null; n: number | null }>
  is_selected: boolean
}

export interface GlobalSelectionResponse {
  selection_metric: string
  selection_unit: string
  selected_model_family: string
  hyperparameter_selection: string
  outer_cv: number | null
  inner_cv: number | null
  n_tied_candidates: number | null
  tie_rule: string
  pooled_observations: number | null
  candidates: SelectionCandidate[]
}

export interface ShapFeature {
  name: string
  description: string
  mean_abs_shap: number
  mean_shap: number
  rank: number
}

export interface ExplainabilityResponse {
  dataset: string
  model: string
  duplicate_policy: string
  n_rows_explained: number
  /** Phase 10 explained training partitions, never the sealed test set. */
  computed_on: string
  phase: number
  explainer: string
  shap_version: string
  design_fingerprint: string
  seed: number
  test_evaluated: boolean
  n_background: number
  features: ShapFeature[]
}

/** Turn a FastAPI error body into one readable sentence plus field names. */
function describe(status: number, body: unknown): { message: string; fields: string[] } {
  const detail = (body as { detail?: unknown } | null)?.detail

  if (Array.isArray(detail)) {
    const fields: string[] = []
    const parts: string[] = []
    for (const item of detail) {
      const entry = item as { loc?: unknown[]; msg?: string }
      const loc = Array.isArray(entry.loc)
        ? entry.loc.filter((piece) => piece !== 'body').join('.')
        : ''
      if (loc) fields.push(String(loc))
      if (entry.msg) parts.push(loc ? `${loc}: ${entry.msg}` : entry.msg)
    }
    return {
      message: parts.length ? parts.join('; ') : 'The request was rejected as invalid.',
      fields,
    }
  }

  if (typeof detail === 'string' && detail.trim()) {
    return { message: detail, fields: [] }
  }

  if (status >= 500) {
    return { message: 'The server could not complete the request.', fields: [] }
  }
  return { message: `Request failed with status ${status}.`, fields: [] }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(`${BASE}${path}`, {
      ...init,
      headers: { 'Content-Type': 'application/json', ...(init?.headers ?? {}) },
    })
  } catch {
    throw new ApiError(
      'Cannot reach the prediction service. Check that the backend is running.',
      0,
    )
  }

  const text = await response.text()
  let body: unknown = null
  if (text) {
    try {
      body = JSON.parse(text)
    } catch {
      // A body that is not JSON is a malformed response, not a prediction.
      if (response.ok) {
        throw new ApiError('The server returned a malformed response.', response.status)
      }
    }
  }

  if (!response.ok) {
    const { message, fields } = describe(response.status, body)
    throw new ApiError(message, response.status, fields)
  }
  if (body === null || typeof body !== 'object') {
    throw new ApiError('The server returned a malformed response.', response.status)
  }
  return body as T
}

export const api = {
  health: () => request<HealthResponse>('/api/health'),
  modelInfo: () => request<ModelInfoResponse>('/api/model-info'),
  finalResults: () => request<FinalResultsResponse>('/api/final-results'),
  globalSelection: () => request<GlobalSelectionResponse>('/api/global-selection'),
  explainability: (dataset: string) =>
    request<ExplainabilityResponse>(`/api/explainability/${encodeURIComponent(dataset)}`),

  predictMetrics: (dataset: string, metrics: Record<string, number>) =>
    request<PredictionResponse>('/api/predict-metrics', {
      method: 'POST',
      body: JSON.stringify({ dataset, metrics }),
    }),
}
