/**
 * Phase 10 global SHAP importance, read from the frozen `.npz` artefacts.
 *
 * What exists in the research, and therefore what this page shows: mean |SHAP|
 * per feature, per project, for the selected model family, computed on the
 * **training partition**. What does not exist, and is therefore not shown:
 * per-instance SHAP for a metric vector a user types in. No attribution is
 * synthesised to fill that gap.
 */
import { Info } from 'lucide-react'
import { useState } from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { api } from '../lib/api'
import { count, num } from '../lib/format'
import { useAsync } from '../lib/useAsync'
import {
  Card,
  EmptyState,
  ErrorNotice,
  PageHeader,
  SectionTitle,
  Spinner,
  StatusBadge,
  Td,
  Th,
} from '../components/ui'
import { AXIS, ChartFrame, GRID, MUTED, SERIES_1, TooltipShell } from '../components/charts'

const DATASETS = ['CM1', 'JM1', 'KC1', 'KC2', 'PC1']

export function Explainability() {
  const [dataset, setDataset] = useState('CM1')
  const shap = useAsync(() => api.explainability(dataset), [dataset])

  return (
    <>
      <PageHeader
        title="Explainability"
        subtitle="Which metrics drove the model, measured with SHAP in Phase 10 of the study. These are the study's own saved attributions, not a fresh calculation."
      />

      <div
        className="mb-6 flex items-start gap-3 rounded-xl border p-4"
        style={{ borderColor: 'var(--hairline)', background: 'var(--accent-wash)' }}
      >
        <Info className="mt-0.5 h-5 w-5 shrink-0" style={{ color: 'var(--accent)' }} aria-hidden="true" />
        <div className="text-sm text-ink-secondary">
          <p>
            <strong className="font-semibold text-ink">
              These are global, training-partition explanations.
            </strong>{' '}
            Phase 10 computed SHAP values over each project's training rows, so they describe how
            the model uses the metrics in general — not why any particular module was flagged.
          </p>
          <p className="mt-2">
            <strong className="font-semibold text-ink">
              Per-prediction explanations are not available.
            </strong>{' '}
            The research artefacts contain no SHAP values for arbitrary user-supplied metrics, and
            this application does not invent them. A prediction on the{' '}
            <a href="/predict" className="underline" style={{ color: 'var(--accent)' }}>
              prediction page
            </a>{' '}
            therefore reports a score and a decision, with no attribution breakdown.
          </p>
        </div>
      </div>

      <Card className="mb-6">
        <SectionTitle
          title="Project"
          hint="Explanations are per project, because each project has its own fitted model."
        />
        <div
          role="group"
          aria-label="Select project"
          className="flex flex-wrap gap-2"
        >
          {DATASETS.map((name) => {
            const active = name === dataset
            return (
              <button
                key={name}
                type="button"
                aria-pressed={active}
                onClick={() => setDataset(name)}
                className="rounded-lg border px-3.5 py-2 text-sm font-medium text-ink"
                style={{
                  borderColor: active ? 'var(--accent)' : 'var(--hairline)',
                  background: active ? 'var(--accent-wash)' : 'transparent',
                }}
              >
                {name}
              </button>
            )
          })}
        </div>
      </Card>

      {shap.loading ? (
        <Spinner label={`Loading SHAP values for ${dataset}`} />
      ) : shap.error ? (
        <ErrorNotice error={shap.error} onRetry={shap.reload} />
      ) : shap.data ? (
        shap.data.features.length === 0 ? (
          <EmptyState>
            This artefact records no feature attributions, so nothing is displayed.
          </EmptyState>
        ) : (
          <>
            <Card className="mb-6">
              <SectionTitle
                title={`Feature importance — ${shap.data.dataset}`}
                hint="Mean absolute SHAP value across the explained rows. Higher means the metric moved this model's output more, in either direction."
                right={
                  <StatusBadge tone={shap.data.test_evaluated ? 'warning' : 'neutral'}>
                    {shap.data.computed_on.replace(/_/g, ' ')}
                  </StatusBadge>
                }
              />
              <ChartFrame
                title="Mean |SHAP| by metric"
                caption={`${shap.data.model.replace(/_/g, ' ')} · ${shap.data.explainer} · ${count(
                  shap.data.n_rows_explained,
                )} rows explained · SHAP ${shap.data.shap_version}`}
              >
                <div style={{ width: '100%', height: 560 }}>
                  <ResponsiveContainer>
                    <BarChart
                      data={shap.data.features}
                      layout="vertical"
                      margin={{ top: 4, right: 24, bottom: 4, left: 8 }}
                    >
                      <CartesianGrid stroke={GRID} horizontal={false} />
                      <XAxis
                        type="number"
                        stroke={AXIS}
                        tick={{ fill: MUTED, fontSize: 11 }}
                        tickLine={false}
                      />
                      <YAxis
                        type="category"
                        dataKey="name"
                        width={130}
                        stroke={AXIS}
                        tick={{ fill: MUTED, fontSize: 11 }}
                        tickLine={false}
                        interval={0}
                      />
                      <Tooltip
                        cursor={{ fill: 'var(--accent-wash)' }}
                        content={({ active, payload }) =>
                          active && payload?.length ? (
                            <TooltipShell
                              title={String(payload[0]?.payload?.name ?? '')}
                              rows={[
                                {
                                  name: 'Mean |SHAP|',
                                  value: num(payload[0]?.payload?.mean_abs_shap, 5),
                                  colour: SERIES_1,
                                },
                                {
                                  name: 'Mean SHAP',
                                  value: num(payload[0]?.payload?.mean_shap, 5),
                                },
                                { name: 'Rank', value: String(payload[0]?.payload?.rank ?? '—') },
                              ]}
                            />
                          ) : null
                        }
                      />
                      <Bar
                        dataKey="mean_abs_shap"
                        fill={SERIES_1}
                        radius={[0, 4, 4, 0]}
                        maxBarSize={14}
                      />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </ChartFrame>
            </Card>

            <Card className="mb-6">
              <SectionTitle
                title="Attribution table"
                hint="The same values, with the signed mean. A positive mean SHAP pushes the model toward predicting defective on average; a negative mean pushes away."
              />
              <div className="overflow-x-auto">
                <table className="w-full min-w-[42rem]">
                  <thead>
                    <tr>
                      <Th align="right">Rank</Th>
                      <Th>Metric</Th>
                      <Th>Meaning</Th>
                      <Th align="right">Mean |SHAP|</Th>
                      <Th align="right">Mean SHAP</Th>
                    </tr>
                  </thead>
                  <tbody>
                    {shap.data.features.map((feature) => (
                      <tr key={feature.name}>
                        <Td align="right">{feature.rank}</Td>
                        <Td mono>{feature.name}</Td>
                        <Td>
                          <span className="text-ink-secondary">{feature.description || '—'}</span>
                        </Td>
                        <Td align="right">{num(feature.mean_abs_shap, 5)}</Td>
                        <Td align="right">
                          {feature.mean_shap >= 0 ? '+' : ''}
                          {num(feature.mean_shap, 5)}
                        </Td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Card>

            <Card className="mb-10">
              <SectionTitle title="Artefact provenance" />
              <dl className="grid gap-x-6 gap-y-3 text-sm sm:grid-cols-2 lg:grid-cols-3">
                {[
                  ['Phase', String(shap.data.phase)],
                  ['Model family', shap.data.model],
                  ['Explainer', shap.data.explainer],
                  ['SHAP version', shap.data.shap_version],
                  ['Duplicate policy', shap.data.duplicate_policy],
                  ['Rows explained', count(shap.data.n_rows_explained)],
                  ['Background sample', count(shap.data.n_background)],
                  ['Computed on', shap.data.computed_on.replace(/_/g, ' ')],
                  ['Test set evaluated', shap.data.test_evaluated ? 'yes' : 'no'],
                  ['Seed', String(shap.data.seed)],
                ].map(([label, value]) => (
                  <div key={label}>
                    <dt className="text-xs tracking-wide text-ink-muted uppercase">{label}</dt>
                    <dd className="mt-0.5 font-mono text-sm text-ink">{value || '—'}</dd>
                  </div>
                ))}
                <div className="sm:col-span-2 lg:col-span-3">
                  <dt className="text-xs tracking-wide text-ink-muted uppercase">
                    Design fingerprint
                  </dt>
                  <dd
                    className="mt-0.5 font-mono text-sm break-all text-ink"
                    title={shap.data.design_fingerprint}
                  >
                    {shap.data.design_fingerprint || '—'}
                  </dd>
                </div>
              </dl>
              <p className="mt-4 text-xs text-ink-secondary">
                Phase 10 explainability outputs are prohibited from being used as a criterion for
                Phase 11 model selection. The protocol and tests enforce this boundary where
                technically possible, but this is not a claim that human use of the information is
                structurally impossible.
              </p>
            </Card>
          </>
        )
      ) : null}
    </>
  )
}
