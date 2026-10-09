/**
 * Phase 11's final held-out evaluation, displayed exactly as recorded.
 *
 * Every number comes from `GET /api/final-results`, which reads
 * `experiments/final/final_test_results.csv`. Nothing is recomputed here, and
 * nothing on this page is derived from a user's prediction.
 */
import { Lock } from 'lucide-react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { api, type FinalResultRow, type SelectionCandidate } from '../lib/api'
import { count, lift, num, pct, prettyConfig } from '../lib/format'
import { useAsync } from '../lib/useAsync'
import {
  Card,
  EmptyState,
  ErrorNotice,
  MetricTile,
  PageHeader,
  SectionTitle,
  Spinner,
  StatusBadge,
  Td,
  Th,
} from '../components/ui'
import {
  AXIS,
  ChartFrame,
  GRID,
  Legend,
  MUTED,
  SERIES_1,
  SERIES_1_SOFT,
  SERIES_2,
  TooltipShell,
} from '../components/charts'

export function Performance() {
  const results = useAsync(() => api.finalResults(), [])
  const selection = useAsync(() => api.globalSelection(), [])

  return (
    <>
      <PageHeader
        title="Model Performance"
        subtitle="The final held-out evaluation from Phase 11 of the study. These are published results read from the frozen artefacts — they are not recalculated by this application and are not affected by anything you enter on the prediction page."
      />

      <div
        className="mb-6 flex items-start gap-3 rounded-xl border p-4"
        style={{ borderColor: 'var(--hairline)', background: 'var(--accent-wash)' }}
      >
        <Lock className="mt-0.5 h-5 w-5 shrink-0" style={{ color: 'var(--accent)' }} aria-hidden="true" />
        <p className="text-sm text-ink-secondary">
          <strong className="font-semibold text-ink">Final held-out evaluation.</strong> Each
          project's test partition was sealed until a model had been selected on cross-validation
          evidence alone, then opened once. The figures below are that single evaluation, served as
          recorded.
        </p>
      </div>

      {results.loading ? (
        <Spinner label="Loading final results" />
      ) : results.error ? (
        <ErrorNotice error={results.error} onRetry={results.reload} />
      ) : results.data ? (
        results.data.datasets.length === 0 ? (
          <EmptyState>
            The final results artefact contains no rows, so there is nothing to display. No figures
            are substituted.
          </EmptyState>
        ) : (
          <>
            <TestResults rows={results.data.datasets} />
            <Card className="mb-6">
              <SectionTitle title="Provenance" />
              <dl className="grid gap-x-6 gap-y-3 text-sm sm:grid-cols-2 lg:grid-cols-4">
                {[
                  ['Evaluation', results.data.evaluation],
                  ['Recomputed here', results.data.recomputed ? 'yes' : 'no'],
                  ['Model family', results.data.model_family],
                  ['Phase / Decision', `${results.data.phase} / ${results.data.decision}`],
                  ['Duplicate policy', results.data.duplicate_policy],
                  ['Feature set', results.data.feature_config],
                  ['Balancing', results.data.balancing],
                  ['Seed', String(results.data.seed)],
                ].map(([label, value]) => (
                  <div key={label}>
                    <dt className="text-xs tracking-wide text-ink-muted uppercase">{label}</dt>
                    <dd className="mt-0.5 font-mono text-sm text-ink">{value || '—'}</dd>
                  </div>
                ))}
                <div className="sm:col-span-2 lg:col-span-4">
                  <dt className="text-xs tracking-wide text-ink-muted uppercase">
                    Design fingerprint
                  </dt>
                  <dd
                    className="mt-0.5 font-mono text-sm break-all text-ink"
                    title={results.data.design_fingerprint}
                  >
                    {results.data.design_fingerprint || '—'}
                  </dd>
                </div>
              </dl>
            </Card>
          </>
        )
      ) : null}

      <Card className="mb-10">
        <SectionTitle
          title="Global model selection"
          hint="One model family was chosen for all five projects, by pooled out-of-fold average precision. Selection used cross-validation evidence only — no test partition was involved."
        />
        {selection.loading ? (
          <Spinner label="Loading selection evidence" />
        ) : selection.error ? (
          <ErrorNotice error={selection.error} onRetry={selection.reload} />
        ) : selection.data ? (
          <Selection
            candidates={selection.data.candidates}
            selected={selection.data.selected_model_family}
            metric={selection.data.selection_metric}
            tieRule={selection.data.tie_rule}
            tied={selection.data.n_tied_candidates}
            pooled={selection.data.pooled_observations}
            outer={selection.data.outer_cv}
            inner={selection.data.inner_cv}
          />
        ) : null}
      </Card>
    </>
  )
}

function TestResults({ rows }: { rows: FinalResultRow[] }) {
  const chart = rows.map((row) => ({
    dataset: row.dataset,
    ap: row.metrics.average_precision ?? 0,
    baseline: row.metrics.ap_baseline ?? 0,
    lift: row.metrics.ap_lift,
  }))

  return (
    <>
      <Card className="mb-6">
        <SectionTitle
          title="Average precision against prevalence"
          hint="Average precision is the study's primary metric. The baseline is each project's test prevalence — the average precision a random ranker would achieve — so the gap between the pair is the signal."
        />
        <ChartFrame
          title="Average precision vs. baseline prevalence, by project"
          caption="Held-out test partitions, Phase 11. Taller bar relative to its baseline means more ranking signal."
        >
          <Legend
            items={[
              { label: 'Average precision', colour: SERIES_1 },
              { label: 'Baseline (prevalence)', colour: SERIES_2 },
            ]}
          />
          <div style={{ width: '100%', height: 260 }}>
            <ResponsiveContainer>
              <BarChart data={chart} margin={{ top: 8, right: 8, bottom: 4, left: 0 }} barGap={2}>
                <CartesianGrid stroke={GRID} vertical={false} />
                <XAxis dataKey="dataset" stroke={AXIS} tick={{ fill: MUTED, fontSize: 11 }} tickLine={false} />
                <YAxis
                  stroke={AXIS}
                  tick={{ fill: MUTED, fontSize: 11 }}
                  tickLine={false}
                  domain={[0, 0.8]}
                  tickFormatter={(value: number) => value.toFixed(1)}
                />
                <Tooltip
                  cursor={{ fill: 'var(--accent-wash)' }}
                  content={({ active, payload, label }) =>
                    active && payload?.length ? (
                      <TooltipShell
                        title={String(label)}
                        rows={[
                          {
                            name: 'Average precision',
                            value: num(payload[0]?.payload?.ap, 4),
                            colour: SERIES_1,
                          },
                          {
                            name: 'Baseline',
                            value: num(payload[0]?.payload?.baseline, 4),
                            colour: SERIES_2,
                          },
                          { name: 'AP lift', value: lift(payload[0]?.payload?.lift) },
                        ]}
                      />
                    ) : null
                  }
                />
                <Bar dataKey="ap" name="Average precision" fill={SERIES_1} radius={[4, 4, 0, 0]} maxBarSize={26} />
                <Bar dataKey="baseline" name="Baseline" fill={SERIES_2} radius={[4, 4, 0, 0]} maxBarSize={26} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </ChartFrame>
      </Card>

      <Card className="mb-6">
        <SectionTitle
          title="Held-out results by project"
          hint="The same numbers as the chart, plus the threshold-dependent metrics. A dash means the artefact records no value."
        />
        <div className="overflow-x-auto">
          <table className="w-full min-w-[56rem]">
            <thead>
              <tr>
                <Th>Project</Th>
                <Th align="right">Test rows</Th>
                <Th align="right">Prevalence</Th>
                <Th align="right">AP</Th>
                <Th align="right">AP lift</Th>
                <Th align="right">ROC AUC</Th>
                <Th align="right">MCC</Th>
                <Th align="right">F1</Th>
                <Th align="right">Precision</Th>
                <Th align="right">Recall</Th>
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => (
                <tr key={row.dataset}>
                  <Td>
                    <span className="font-medium">{row.dataset}</span>
                  </Td>
                  <Td align="right">{count(row.n_test)}</Td>
                  <Td align="right">{pct(row.test_prevalence)}</Td>
                  <Td align="right">{num(row.metrics.average_precision)}</Td>
                  <Td align="right">{lift(row.metrics.ap_lift)}</Td>
                  <Td align="right">{num(row.metrics.roc_auc)}</Td>
                  <Td align="right">{num(row.metrics.mcc)}</Td>
                  <Td align="right">{num(row.metrics.f1)}</Td>
                  <Td align="right">{num(row.metrics.precision)}</Td>
                  <Td align="right">{num(row.metrics.recall)}</Td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="mt-4 text-xs text-ink-secondary">
          Threshold-dependent metrics (MCC, F1, precision, recall) are measured at each project's
          primary threshold, fitted on training data under the MCC-maximising policy. Average
          precision and ROC AUC are threshold-free.
        </p>
      </Card>

      <div className="mb-6 grid gap-5 lg:grid-cols-2">
        {rows.map((row) => (
          <ProjectDetail key={row.dataset} row={row} />
        ))}
      </div>
    </>
  )
}

function ProjectDetail({ row }: { row: FinalResultRow }) {
  const { tn, fp, fn, tp } = row.confusion
  return (
    <Card>
      <SectionTitle
        title={row.dataset}
        hint={prettyConfig(row.selected_config)}
        right={
          <StatusBadge tone="neutral">
            {row.threshold_policy} @ {num(row.threshold_value, 3)}
          </StatusBadge>
        }
      />

      <div className="mb-4 grid grid-cols-2 gap-3">
        <MetricTile label="AP" value={num(row.metrics.average_precision)} caption={`lift ${lift(row.metrics.ap_lift)}`} />
        <MetricTile label="MCC" value={num(row.metrics.mcc)} caption="at primary threshold" />
      </div>

      <h4 className="mb-2 text-xs font-semibold tracking-wide text-ink-muted uppercase">
        Confusion matrix
      </h4>
      <div className="overflow-x-auto">
        <table className="w-full">
          <thead>
            <tr>
              <Th />
              <Th align="right">Predicted clean</Th>
              <Th align="right">Predicted defective</Th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <Td>Actually clean</Td>
              <Td align="right">{count(tn)}</Td>
              <Td align="right">{count(fp)}</Td>
            </tr>
            <tr>
              <Td>Actually defective</Td>
              <Td align="right">{count(fn)}</Td>
              <Td align="right">{count(tp)}</Td>
            </tr>
          </tbody>
        </table>
      </div>

      {row.operating_points.length > 0 ? (
        <>
          <h4 className="mt-4 mb-2 text-xs font-semibold tracking-wide text-ink-muted uppercase">
            Operating points
          </h4>
          <div className="overflow-x-auto">
            <table className="w-full min-w-[26rem]">
              <thead>
                <tr>
                  <Th>Policy</Th>
                  <Th align="right">Threshold</Th>
                  <Th align="right">MCC</Th>
                  <Th align="right">F1</Th>
                  <Th align="right">Flagged</Th>
                </tr>
              </thead>
              <tbody>
                {row.operating_points.map((point) => (
                  <tr key={point.policy}>
                    <Td>
                      <span className="font-mono text-xs">{point.policy}</span>
                      {point.is_primary ? (
                        <span className="ml-2 text-xs font-medium" style={{ color: 'var(--accent)' }}>
                          primary
                        </span>
                      ) : null}
                    </Td>
                    <Td align="right">{num(point.threshold, 3)}</Td>
                    <Td align="right">{num(point.mcc)}</Td>
                    <Td align="right">{num(point.f1)}</Td>
                    <Td align="right">{pct(point.positive_rate)}</Td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="mt-3 text-xs text-ink-secondary">
            All four thresholds were fitted on training data. Reading across them is a sensitivity
            view, not a selection menu — the primary policy was fixed before the test set was
            opened.
          </p>
        </>
      ) : null}
    </Card>
  )
}

function Selection({
  candidates,
  selected,
  metric,
  tieRule,
  tied,
  pooled,
  outer,
  inner,
}: {
  candidates: SelectionCandidate[]
  selected: string
  metric: string
  tieRule: string
  tied: number | null
  pooled: number | null
  outer: number | null
  inner: number | null
}) {
  const ordered = [...candidates].sort(
    (a, b) => (b.pooled_average_precision ?? 0) - (a.pooled_average_precision ?? 0),
  )

  const chart = ordered.map((row) => ({
    model: row.model.replace(/_/g, ' '),
    ap: row.pooled_average_precision ?? 0,
    selected: row.is_selected,
  }))

  return (
    <>
      <ChartFrame
        title="Pooled out-of-fold average precision by model family"
        caption={`${count(pooled)} pooled observations. The selected family is filled; the others are shown in the same hue at a lighter step.`}
      >
        <div style={{ width: '100%', height: 240 }}>
          <ResponsiveContainer>
            <BarChart
              data={chart}
              layout="vertical"
              margin={{ top: 4, right: 56, bottom: 4, left: 8 }}
            >
              <CartesianGrid stroke={GRID} horizontal={false} />
              <XAxis
                type="number"
                domain={[0, 0.5]}
                stroke={AXIS}
                tick={{ fill: MUTED, fontSize: 11 }}
                tickLine={false}
                tickFormatter={(value: number) => value.toFixed(1)}
              />
              <YAxis
                type="category"
                dataKey="model"
                width={150}
                stroke={AXIS}
                tick={{ fill: MUTED, fontSize: 11 }}
                tickLine={false}
              />
              <Tooltip
                cursor={{ fill: 'var(--accent-wash)' }}
                content={({ active, payload }) =>
                  active && payload?.length ? (
                    <TooltipShell
                      title={String(payload[0]?.payload?.model ?? '')}
                      rows={[
                        {
                          name: 'Pooled AP',
                          value: num(payload[0]?.payload?.ap, 4),
                          colour: SERIES_1,
                        },
                        ...(payload[0]?.payload?.selected
                          ? [{ name: 'Status', value: 'selected' }]
                          : []),
                      ]}
                    />
                  ) : null
                }
              />
              <Bar dataKey="ap" radius={[0, 4, 4, 0]} maxBarSize={22}>
                {chart.map((row) => (
                  <Cell key={row.model} fill={row.selected ? SERIES_1 : SERIES_1_SOFT} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </ChartFrame>

      <div className="mt-5 overflow-x-auto">
        <table className="w-full min-w-[34rem]">
          <thead>
            <tr>
              <Th>Model family</Th>
              <Th align="right">Pooled AP</Th>
              <Th>Outcome</Th>
            </tr>
          </thead>
          <tbody>
            {ordered.map((row) => (
              <tr key={row.model}>
                <Td mono>{row.model}</Td>
                <Td align="right">{num(row.pooled_average_precision, 4)}</Td>
                <Td>
                  {row.is_selected ? (
                    <StatusBadge tone="good">Selected</StatusBadge>
                  ) : (
                    <span className="text-ink-muted">—</span>
                  )}
                </Td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <dl className="mt-5 grid gap-x-6 gap-y-3 text-sm sm:grid-cols-2 lg:grid-cols-3">
        {[
          ['Selection metric', metric],
          ['Selected family', selected],
          ['Tied candidates', tied === null ? '—' : String(tied)],
          ['Tie rule', tieRule],
          ['Outer CV folds', outer === null ? '—' : String(outer)],
          ['Inner CV folds', inner === null ? '—' : String(inner)],
        ].map(([label, value]) => (
          <div key={label}>
            <dt className="text-xs tracking-wide text-ink-muted uppercase">{label}</dt>
            <dd className="mt-0.5 font-mono text-sm text-ink">{value || '—'}</dd>
          </div>
        ))}
      </dl>
      <p className="mt-4 text-xs text-ink-secondary">
        Per-dataset out-of-fold figures are recorded in the artefact as descriptive only: the
        selection was made on the pooled value, so reading the per-dataset column as a league table
        would be a different decision rule from the one the study pre-registered. See{' '}
        <a href="/methodology" className="underline" style={{ color: 'var(--accent)' }}>
          Methodology
        </a>
        .
      </p>
      <p className="mt-2 text-xs text-ink-muted">
        The chart's x-domain is fixed to 0–0.5 so bar lengths stay comparable across reloads.
      </p>
    </>
  )
}
