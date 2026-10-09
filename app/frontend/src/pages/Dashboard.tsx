import { ArrowRight, Database, Lock } from 'lucide-react'
import { Link } from 'react-router-dom'
import { api } from '../lib/api'
import { count, num, shortHash } from '../lib/format'
import { useAsync } from '../lib/useAsync'
import {
  Card,
  ErrorNotice,
  MetricTile,
  PageHeader,
  SectionTitle,
  Spinner,
  StatusBadge,
  Td,
  Th,
} from '../components/ui'

const LINKS = [
  {
    to: '/predict',
    title: 'Defect Prediction',
    blurb: 'Enter the 21 canonical metrics for a module and score it against a project model.',
  },
  {
    to: '/performance',
    title: 'Model Performance',
    blurb: 'The Phase 11 held-out evaluation, exactly as the frozen artefacts record it.',
  },
  {
    to: '/methodology',
    title: 'Methodology',
    blurb: 'Datasets, metrics, model selection, and the reproducibility limitations.',
  },
]

export function Dashboard() {
  const health = useAsync(() => api.health(), [])
  const info = useAsync(() => api.modelInfo(), [])

  return (
    <>
      <PageHeader
        title="Overview"
        subtitle="Defect prediction from repository-based software metrics, served by the frozen final models of a cross-dataset empirical study. The application predicts only: it never trains, tunes, or re-evaluates."
      />

      {health.loading ? (
        <Spinner label="Checking service health" />
      ) : health.error ? (
        <ErrorNotice error={health.error} onRetry={health.reload} />
      ) : health.data ? (
        <>
          <div className="mb-6 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <MetricTile
              label="Service"
              value={health.data.status === 'ok' ? 'Healthy' : 'Degraded'}
              caption={health.data.models_loadable ? 'All models loaded' : 'A model failed to load'}
              emphasis={health.data.status === 'ok'}
            />
            <MetricTile
              label="Model family"
              value={health.data.model_family.replace(/_/g, ' ')}
              caption="Selected globally by Phase 11"
            />
            <MetricTile
              label="Projects"
              value={String(health.data.datasets_available.length)}
              caption={health.data.datasets_available.join(' · ')}
            />
            <MetricTile
              label="Input features"
              value={String(health.data.n_features)}
              caption="Canonical NASA/PROMISE metrics"
            />
          </div>

          <Card className="mb-6">
            <SectionTitle
              title="Service status"
              right={
                <StatusBadge tone={health.data.status === 'ok' ? 'good' : 'warning'}>
                  {health.data.status === 'ok' ? 'Operational' : 'Degraded'}
                </StatusBadge>
              }
              hint="Reported by GET /api/health. Every final model is loaded at startup so a missing artefact surfaces here rather than mid-request."
            />
          </Card>
        </>
      ) : null}

      <Card className="mb-6">
        <SectionTitle
          title="Supported projects"
          hint="Each project carries its own fitted pipeline, hyperparameters and decision threshold. Values are read from the frozen Phase 11 artefacts."
        />
        {info.loading ? (
          <Spinner label="Loading model information" />
        ) : info.error ? (
          <ErrorNotice error={info.error} onRetry={info.reload} />
        ) : info.data ? (
          <>
            <div className="overflow-x-auto">
              <table className="w-full min-w-[40rem]">
                <thead>
                  <tr>
                    <Th>Project</Th>
                    <Th align="right">Training rows</Th>
                    <Th align="right">Defective</Th>
                    <Th align="right">Threshold</Th>
                    <Th>Policy</Th>
                    <Th>Threshold source</Th>
                  </tr>
                </thead>
                <tbody>
                  {info.data.datasets.map((row) => (
                    <tr key={row.dataset}>
                      <Td>
                        <span className="inline-flex items-center gap-2 font-medium">
                          <Database className="h-3.5 w-3.5 text-ink-muted" aria-hidden="true" />
                          {row.dataset}
                        </span>
                      </Td>
                      <Td align="right">{count(row.n_train)}</Td>
                      <Td align="right">{count(row.n_defective_train)}</Td>
                      <Td align="right">{num(row.threshold, 4)}</Td>
                      <Td mono>{row.threshold_policy}</Td>
                      <Td mono>{row.threshold_source}</Td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <dl className="mt-5 grid gap-x-6 gap-y-3 text-sm sm:grid-cols-2 lg:grid-cols-4">
              {[
                ['Phase', String(info.data.phase)],
                ['Decision', String(info.data.decision)],
                ['Feature set', info.data.feature_config],
                ['Duplicate policy', info.data.duplicate_policy],
                ['Balancing', info.data.balancing],
                ['Seed', String(info.data.seed)],
              ].map(([label, value]) => (
                <div key={label}>
                  <dt className="text-xs tracking-wide text-ink-muted uppercase">{label}</dt>
                  <dd className="mt-0.5 font-mono text-sm text-ink">{value || '—'}</dd>
                </div>
              ))}
              <div className="sm:col-span-2">
                <dt className="text-xs tracking-wide text-ink-muted uppercase">
                  Design fingerprint
                </dt>
                <dd
                  className="mt-0.5 font-mono text-sm text-ink"
                  title={info.data.design_fingerprint}
                >
                  {shortHash(info.data.design_fingerprint, 16)}…
                </dd>
              </div>
            </dl>
          </>
        ) : null}
      </Card>

      <div className="mb-6 grid gap-4 md:grid-cols-3">
        {LINKS.map((link) => (
          <Link
            key={link.to}
            to={link.to}
            className="group rounded-xl border bg-surface p-5 transition-colors hover:bg-accent-wash"
            style={{ borderColor: 'var(--hairline)' }}
          >
            <p className="flex items-center justify-between gap-2 font-semibold text-ink">
              {link.title}
              <ArrowRight
                className="h-4 w-4 shrink-0 text-ink-muted transition-transform group-hover:translate-x-0.5"
                aria-hidden="true"
              />
            </p>
            <p className="mt-1.5 text-sm text-ink-secondary">{link.blurb}</p>
          </Link>
        ))}
      </div>

      <Card>
        <div className="flex items-start gap-3">
          <Lock className="mt-0.5 h-5 w-5 shrink-0 text-ink-muted" aria-hidden="true" />
          <div>
            <h2 className="font-semibold text-ink">Research firewall</h2>
            <p className="mt-1.5 text-sm text-ink-secondary">
              This application reads the frozen research artefacts and predicts. It does not fit,
              tune, re-evaluate, or write anything back. The published results shown under Model
              Performance are served as recorded, never recomputed. Source-code metric extraction
              is deliberately not implemented.
            </p>
          </div>
        </div>
      </Card>
    </>
  )
}
