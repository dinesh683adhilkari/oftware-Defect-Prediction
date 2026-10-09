/**
 * Mode B — Advanced Metrics. The only research-grade prediction route.
 *
 * The researcher supplies the 21 canonical metrics; they are posted to
 * `POST /api/predict-metrics`, which scores them with the frozen fitted
 * pipeline for the chosen project. Every number shown in the result comes from
 * that response. There is no client-side scoring, no fallback value, and no
 * placeholder: if the request fails, an error is shown and no verdict appears.
 */
import { FlaskConical, RotateCcw, ShieldCheck, Send } from 'lucide-react'
import { useMemo, useState } from 'react'
import { ApiError, api, type PredictionResponse } from '../lib/api'
import {
  CANONICAL_ORDER,
  FALLBACK_DESCRIPTIONS,
  FEATURE_GROUPS,
  HINTS,
  INTEGER_METRICS,
  SYNTHETIC_EXAMPLE,
  type FeatureName,
} from '../lib/features'
import { num, pct } from '../lib/format'
import { useAsync } from '../lib/useAsync'
import {
  Card,
  ErrorNotice,
  InfoTip,
  MetricTile,
  PageHeader,
  SectionTitle,
  Spinner,
  StatusBadge,
} from '../components/ui'

type Draft = Record<string, string>

const EMPTY: Draft = Object.fromEntries(CANONICAL_ORDER.map((name) => [name, '']))

/** Client-side gate. The backend validates again; this is for fast feedback. */
function validate(draft: Draft): Record<string, string> {
  const problems: Record<string, string> = {}
  for (const name of CANONICAL_ORDER) {
    const raw = (draft[name] ?? '').trim()
    if (!raw) {
      problems[name] = 'Required'
      continue
    }
    const value = Number(raw)
    if (!Number.isFinite(value)) {
      problems[name] = 'Must be a finite number'
      continue
    }
    if (value < 0) {
      problems[name] = 'Cannot be negative'
      continue
    }
    if (INTEGER_METRICS.has(name) && !Number.isInteger(value)) {
      problems[name] = 'Must be a whole count'
    }
  }
  return problems
}

export function Predict() {
  const info = useAsync(() => api.modelInfo(), [])

  const [dataset, setDataset] = useState('CM1')
  const [draft, setDraft] = useState<Draft>(EMPTY)
  const [problems, setProblems] = useState<Record<string, string>>({})
  const [touched, setTouched] = useState(false)
  const [usedExample, setUsedExample] = useState(false)

  const [pending, setPending] = useState(false)
  const [result, setResult] = useState<PredictionResponse | null>(null)
  const [failure, setFailure] = useState<unknown>(null)

  const datasets = info.data?.datasets.map((row) => row.dataset) ?? [
    'CM1',
    'JM1',
    'KC1',
    'KC2',
    'PC1',
  ]
  const descriptions = useMemo(() => {
    const live: Record<string, string> = { ...FALLBACK_DESCRIPTIONS }
    for (const feature of info.data?.features ?? []) live[feature.name] = feature.description
    return live
  }, [info.data])

  const invalidCount = Object.keys(problems).length

  function set(name: string, value: string) {
    setDraft((current) => ({ ...current, [name]: value }))
    if (touched) {
      setProblems(validate({ ...draft, [name]: value }))
    }
  }

  function reset() {
    setDraft(EMPTY)
    setProblems({})
    setTouched(false)
    setResult(null)
    setFailure(null)
    setUsedExample(false)
  }

  function loadExample() {
    setDraft(
      Object.fromEntries(
        CANONICAL_ORDER.map((name) => [name, String(SYNTHETIC_EXAMPLE[name as FeatureName])]),
      ),
    )
    setProblems({})
    setTouched(false)
    setResult(null)
    setFailure(null)
    setUsedExample(true)
  }

  async function submit(event: React.FormEvent) {
    event.preventDefault()
    setTouched(true)
    const found = validate(draft)
    setProblems(found)
    if (Object.keys(found).length > 0) {
      setResult(null)
      setFailure(null)
      return
    }

    const metrics = Object.fromEntries(
      CANONICAL_ORDER.map((name) => [name, Number(draft[name])]),
    ) as Record<string, number>

    setPending(true)
    setFailure(null)
    setResult(null)
    try {
      setResult(await api.predictMetrics(dataset, metrics))
    } catch (cause) {
      setFailure(cause)
    } finally {
      setPending(false)
    }
  }

  return (
    <>
      <PageHeader
        title="Defect Prediction"
        subtitle="Supply the 21 canonical metrics for one module and score them against a project's frozen final model. This is Mode B — Advanced Metrics, the only research-grade prediction route in this application."
      />

      <div
        className="mb-6 flex items-start gap-3 rounded-xl border p-4"
        style={{ borderColor: 'var(--hairline)', background: 'var(--accent-wash)' }}
      >
        <ShieldCheck className="mt-0.5 h-5 w-5 shrink-0" style={{ color: 'var(--accent)' }} aria-hidden="true" />
        <p className="text-sm text-ink-secondary">
          A prediction here is a model output for the metrics you entered. It is{' '}
          <strong className="font-semibold text-ink">not</strong> a held-out test result, and it
          says nothing about any NASA module. Source-code upload is not supported — see{' '}
          <a href="/methodology" className="underline" style={{ color: 'var(--accent)' }}>
            Methodology
          </a>{' '}
          for why.
        </p>
      </div>

      <form onSubmit={submit} noValidate>
        <Card className="mb-6">
          <SectionTitle
            title="Project"
            hint="Each project has its own fitted pipeline and its own decision threshold, both frozen by Phase 11."
          />
          <div className="flex flex-wrap items-end gap-4">
            <div>
              <label htmlFor="dataset" className="mb-1.5 block text-sm font-medium text-ink">
                Dataset
              </label>
              <select
                id="dataset"
                name="dataset"
                value={dataset}
                onChange={(event) => {
                  setDataset(event.target.value)
                  setResult(null)
                  setFailure(null)
                }}
                className="rounded-lg border bg-surface px-3 py-2 text-sm text-ink"
                style={{ borderColor: 'var(--hairline)' }}
              >
                {datasets.map((name) => (
                  <option key={name} value={name}>
                    {name}
                  </option>
                ))}
              </select>
            </div>

            <div className="flex gap-2">
              <button
                type="button"
                onClick={loadExample}
                className="inline-flex items-center gap-2 rounded-lg border px-3 py-2 text-sm font-medium text-ink hover:bg-accent-wash"
                style={{ borderColor: 'var(--hairline)' }}
              >
                <FlaskConical className="h-4 w-4" aria-hidden="true" />
                Load synthetic example
              </button>
              <button
                type="button"
                onClick={reset}
                className="inline-flex items-center gap-2 rounded-lg border px-3 py-2 text-sm font-medium text-ink hover:bg-accent-wash"
                style={{ borderColor: 'var(--hairline)' }}
              >
                <RotateCcw className="h-4 w-4" aria-hidden="true" />
                Reset
              </button>
            </div>
          </div>

          {usedExample ? (
            <p className="mt-4 text-sm text-ink-secondary">
              <strong className="font-semibold text-ink">Synthetic example loaded.</strong> These
              values were invented for demonstration and satisfy the published Halstead identities
              and McCabe bounds. They are not a row from any dataset, training or test.
            </p>
          ) : null}
        </Card>

        {FEATURE_GROUPS.map((group) => (
          <Card key={group.id} className="mb-6">
            <SectionTitle title={group.title} hint={group.blurb} />
            <div className="grid gap-x-5 gap-y-4 sm:grid-cols-2 lg:grid-cols-3">
              {group.features.map((name) => {
                const problem = problems[name]
                const described = descriptions[name] ?? ''
                const hint = HINTS[name]
                return (
                  <div key={name}>
                    <div className="mb-1.5 flex items-center gap-1.5">
                      <label
                        htmlFor={`metric-${name}`}
                        className="font-mono text-sm font-medium text-ink"
                      >
                        {name}
                      </label>
                      <InfoTip
                        label={name}
                        text={hint ? `${described}. ${hint}` : described}
                      />
                    </div>
                    <input
                      id={`metric-${name}`}
                      name={name}
                      type="number"
                      inputMode="decimal"
                      step={INTEGER_METRICS.has(name) ? '1' : 'any'}
                      min="0"
                      value={draft[name] ?? ''}
                      onChange={(event) => set(name, event.target.value)}
                      onBlur={() => {
                        setTouched(true)
                        setProblems(validate(draft))
                      }}
                      aria-invalid={problem ? true : undefined}
                      aria-describedby={problem ? `error-${name}` : `desc-${name}`}
                      className="nums w-full rounded-lg border bg-surface px-3 py-2 text-sm text-ink"
                      style={{ borderColor: problem ? 'var(--critical)' : 'var(--hairline)' }}
                    />
                    <p
                      id={problem ? `error-${name}` : `desc-${name}`}
                      className="mt-1 text-xs"
                      style={{ color: problem ? 'var(--critical)' : 'var(--ink-muted)' }}
                    >
                      {problem ?? described}
                    </p>
                  </div>
                )
              })}
            </div>
          </Card>
        ))}

        <div className="mb-8 flex flex-wrap items-center gap-4">
          <button
            type="submit"
            disabled={pending}
            className="inline-flex items-center gap-2 rounded-lg px-4 py-2.5 text-sm font-semibold disabled:opacity-60"
            style={{ background: 'var(--accent)', color: 'var(--accent-ink)' }}
          >
            <Send className="h-4 w-4" aria-hidden="true" />
            {pending ? 'Scoring…' : 'Predict'}
          </button>
          {pending ? <Spinner label="Scoring with the frozen model" /> : null}
          {touched && invalidCount > 0 ? (
            <p role="alert" className="text-sm" style={{ color: 'var(--critical)' }}>
              {invalidCount} of 21 metrics {invalidCount === 1 ? 'needs' : 'need'} attention.
              Nothing was sent.
            </p>
          ) : null}
        </div>
      </form>

      {failure ? (
        <div className="mb-8">
          <ErrorNotice error={failure} />
          {failure instanceof ApiError && failure.status === 422 ? (
            <p className="mt-2 text-xs text-ink-muted">
              The backend enforces the same contract independently: exactly the 21 canonical
              metrics, every one a finite number.
            </p>
          ) : null}
        </div>
      ) : null}

      {result ? <Result result={result} /> : null}
    </>
  )
}

function Result({ result }: { result: PredictionResponse }) {
  const defective = result.prediction === 1
  const margin = result.score - result.threshold

  return (
    <Card className="mb-10">
      <SectionTitle
        title="Model output"
        hint="Every value below is taken from the backend response."
        right={
          <StatusBadge tone={defective ? 'critical' : 'good'}>
            {result.label}
          </StatusBadge>
        }
      />

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <MetricTile
          label="Score"
          value={num(result.score, 4)}
          caption="Positive-class score"
          emphasis
        />
        <MetricTile
          label="Threshold"
          value={num(result.threshold, 4)}
          caption={`${result.dataset} · fitted from training data`}
        />
        <MetricTile
          label="Margin"
          value={`${margin >= 0 ? '+' : ''}${num(margin, 4)}`}
          caption="Score minus threshold"
        />
        <MetricTile
          label="Decision"
          value={defective ? 'Defective' : 'Non-defective'}
          caption={`score ${defective ? '≥' : '<'} threshold`}
        />
      </div>

      <dl className="mt-5 grid gap-x-6 gap-y-2 text-sm sm:grid-cols-2">
        <div className="flex justify-between gap-4 sm:block">
          <dt className="text-ink-muted">Project</dt>
          <dd className="font-medium text-ink">{result.dataset}</dd>
        </div>
        <div className="flex justify-between gap-4 sm:block">
          <dt className="text-ink-muted">Model family</dt>
          <dd className="font-medium text-ink">{result.model}</dd>
        </div>
      </dl>

      <p className="mt-5 text-xs text-ink-secondary">
        The decision rule is exactly <span className="font-mono">score ≥ threshold</span>, using the
        per-project threshold the research fitted on training data under the MCC-maximising policy
        — not a default of 0.5. Prevalence in these projects is {pct(0.0676, 1)}–{pct(0.2095, 1)},
        so a score well below 0.5 can still be the flagging point.
      </p>

      <details className="mt-4">
        <summary className="cursor-pointer text-sm font-medium text-ink">
          Metrics the model received ({Object.keys(result.metrics).length})
        </summary>
        <div className="mt-3 grid gap-x-6 gap-y-1 sm:grid-cols-2 lg:grid-cols-3">
          {CANONICAL_ORDER.filter((name) => name in result.metrics).map((name) => (
            <div key={name} className="flex justify-between gap-3 text-sm">
              <span className="font-mono text-xs text-ink-muted">{name}</span>
              <span className="nums text-ink">{result.metrics[name]}</span>
            </div>
          ))}
        </div>
      </details>
    </Card>
  )
}
