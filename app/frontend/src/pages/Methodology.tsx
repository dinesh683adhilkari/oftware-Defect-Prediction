/**
 * How the study was conducted, and what this application can and cannot claim.
 *
 * The reproducibility section states the Stage 2b verification result plainly:
 * source-code metric extraction is not supported, and the reasons are specific
 * and evidenced rather than hedged.
 */
import { AlertTriangle, BookOpen, FileCode2 } from 'lucide-react'
import { api } from '../lib/api'
import { count, num } from '../lib/format'
import { useAsync } from '../lib/useAsync'
import {
  Card,
  ErrorNotice,
  PageHeader,
  SectionTitle,
  Spinner,
  Td,
  Th,
} from '../components/ui'
import {
  CANONICAL_ORDER,
  FALLBACK_DESCRIPTIONS,
  FEATURE_GROUPS,
} from '../lib/features'

const PROJECTS = [
  {
    dataset: 'CM1',
    language: 'Not established in the repository',
    system: 'NASA spacecraft instrument (language attributed only in secondary sources)',
    lineage: 'NASA MDP mirror (40-attribute schema)',
  },
  {
    dataset: 'JM1',
    language: 'C',
    system: 'Real-time predictive ground system',
    lineage: 'PROMISE (22 attributes)',
  },
  {
    dataset: 'KC1',
    language: 'C++',
    system: 'Storage management for receiving and processing ground data',
    lineage: 'PROMISE (22 attributes)',
  },
  {
    dataset: 'KC2',
    language: 'C++',
    system: 'Science data processing; another part of the KC1 project',
    lineage: 'PROMISE (22 attributes); no MDP original exists',
  },
  {
    dataset: 'PC1',
    language: 'C',
    system: 'Flight software for an earth-orbiting satellite',
    lineage: 'PROMISE (22 attributes)',
  },
]

export function Methodology() {
  const info = useAsync(() => api.modelInfo(), [])

  const descriptions: Record<string, string> = { ...FALLBACK_DESCRIPTIONS }
  for (const feature of info.data?.features ?? []) descriptions[feature.name] = feature.description

  return (
    <>
      <PageHeader
        title="Methodology"
        subtitle="Predicting software defects using machine learning and repository-based software metrics: a cross-dataset empirical study. This page describes what the models are, how they were chosen, and what the application is careful not to claim."
      />

      <Card className="mb-6">
        <SectionTitle
          title="The five projects"
          hint="Five NASA datasets from the PROMISE repository and the NASA Metrics Data Program. A 'module' is the smallest unit of functionality — one C function or one C++ method — not a file or a class."
        />
        <div className="overflow-x-auto">
          <table className="w-full min-w-[48rem]">
            <thead>
              <tr>
                <Th>Project</Th>
                <Th>Language</Th>
                <Th>System</Th>
                <Th>Lineage</Th>
              </tr>
            </thead>
            <tbody>
              {PROJECTS.map((project) => (
                <tr key={project.dataset}>
                  <Td>
                    <span className="font-medium">{project.dataset}</span>
                  </Td>
                  <Td>{project.language}</Td>
                  <Td>
                    <span className="text-ink-secondary">{project.system}</span>
                  </Td>
                  <Td>
                    <span className="text-ink-secondary">{project.lineage}</span>
                  </Td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="mt-4 text-sm text-ink-secondary">
          Languages for JM1, KC1, KC2 and PC1 are stated in the dataset headers themselves. CM1's
          is not: it came from the MDP mirror, which carries no descriptive header, so this
          application does not assert a language for it.
        </p>
      </Card>

      <Card className="mb-6">
        <SectionTitle
          title="The 21 canonical metrics"
          hint="Every model takes exactly these 21 features, in this order. Descriptions come from the backend, which reads them from the research package."
        />
        {info.loading ? (
          <Spinner label="Loading the feature catalogue" />
        ) : info.error ? (
          <ErrorNotice error={info.error} onRetry={info.reload} />
        ) : null}

        <div className="grid gap-5 md:grid-cols-2">
          {FEATURE_GROUPS.map((group) => (
            <div key={group.id}>
              <h3 className="text-sm font-semibold text-ink">{group.title}</h3>
              <p className="mt-1 mb-2 text-xs text-ink-secondary">{group.blurb}</p>
              <dl className="space-y-1.5">
                {group.features.map((name) => (
                  <div key={name} className="flex gap-3 text-sm">
                    <dt className="w-36 shrink-0 font-mono text-xs text-ink">{name}</dt>
                    <dd className="text-ink-secondary">{descriptions[name]}</dd>
                  </div>
                ))}
              </dl>
            </div>
          ))}
        </div>
        <p className="mt-5 text-xs text-ink-muted">
          Canonical order: <span className="font-mono">{CANONICAL_ORDER.join(', ')}</span>
        </p>
      </Card>

      <Card className="mb-6">
        <SectionTitle
          title="Global selection, then dataset-specific fitting"
          hint="These are two different decisions, and conflating them would misstate what the study did."
        />
        <div className="grid gap-5 md:grid-cols-2">
          <div
            className="rounded-xl border p-4"
            style={{ borderColor: 'var(--hairline)', background: 'var(--surface-raised)' }}
          >
            <h3 className="font-semibold text-ink">1 · One family chosen globally</h3>
            <p className="mt-2 text-sm text-ink-secondary">
              Six candidate model families were compared by <strong>pooled</strong> out-of-fold
              average precision across all five projects at once — one number per family, over
              {' '}
              {count(12103)} pooled observations. Random forest won and became the single model
              family for every project. Because selection was pooled, a per-project out-of-fold
              table is descriptive only: treating it as a league table would be a different
              decision rule from the one the study pre-registered.
            </p>
          </div>
          <div
            className="rounded-xl border p-4"
            style={{ borderColor: 'var(--hairline)', background: 'var(--surface-raised)' }}
          >
            <h3 className="font-semibold text-ink">2 · Each project fitted separately</h3>
            <p className="mt-2 text-sm text-ink-secondary">
              Within that one family, each project received its own fitted pipeline, its own
              hyperparameters carried forward from the tuning phase, and its own decision
              threshold fitted on its training data. So the <em>family</em> is global; the{' '}
              <em>model</em>, the <em>hyperparameters</em> and the <em>threshold</em> are
              per-project. Scoring CM1 metrics against the JM1 model would be a category error, so
              the dataset is a required field.
            </p>
          </div>
        </div>

        {info.data ? (
          <div className="mt-5 overflow-x-auto">
            <table className="w-full min-w-[44rem]">
              <thead>
                <tr>
                  <Th>Project</Th>
                  <Th align="right">Threshold</Th>
                  <Th>Policy</Th>
                  <Th>Fitted hyperparameters</Th>
                </tr>
              </thead>
              <tbody>
                {info.data.datasets.map((row) => (
                  <tr key={row.dataset}>
                    <Td>
                      <span className="font-medium">{row.dataset}</span>
                    </Td>
                    <Td align="right">{num(row.threshold, 4)}</Td>
                    <Td mono>{row.threshold_policy}</Td>
                    <Td mono>
                      {Object.entries(row.hyperparameters)
                        .map(([key, value]) => `${key}=${value === null ? 'none' : String(value)}`)
                        .join(', ')}
                    </Td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : null}

        <p className="mt-4 text-sm text-ink-secondary">
          Thresholds come from training data only, under the MCC-maximising policy. They are well
          below 0.5 for most projects because defects are a 6.8%–21.0% minority: a default 0.5 cut
          would flag almost nothing.
        </p>
      </Card>

      <Card className="mb-6">
        <SectionTitle
          title="Evaluation protocol"
          hint="Why the numbers on the performance page can be read as held-out results."
        />
        <ul className="space-y-2.5 text-sm text-ink-secondary">
          {[
            'Nested cross-validation: 5 outer folds, 5 inner folds, stratified, at a fixed seed. Hyperparameters were chosen inside the inner loop only.',
            'Average precision is the primary metric, reported alongside AP-lift over each project’s prevalence, because accuracy is uninformative at these class ratios.',
            'Each project’s test partition was sealed until a model family had been selected on cross-validation evidence alone, then opened exactly once.',
            'Confidence intervals in the study come from a paired cluster bootstrap over feature-identical groups, with Holm–Bonferroni correction inside each dataset × duplicate-policy family.',
            'Duplicate rows were retained in the primary track, with an exact-deduplication track reported as a sensitivity analysis.',
          ].map((line) => (
            <li key={line} className="flex gap-2.5">
              <span aria-hidden="true" className="mt-2 h-1 w-1 shrink-0 rounded-full" style={{ background: 'var(--ink-muted)' }} />
              {line}
            </li>
          ))}
        </ul>
      </Card>

      <Card className="mb-6">
        <div className="mb-4 flex items-start gap-3">
          <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0" style={{ color: 'var(--warning)' }} aria-hidden="true" />
          <div>
            <h2 className="font-semibold text-ink">
              Limitations: reproducing these metrics from source code
            </h2>
            <p className="mt-1.5 text-sm text-ink-secondary">
              This application accepts the 21 metrics directly. It deliberately does{' '}
              <strong className="font-semibold text-ink">not</strong> accept source code, and that
              is a scientific decision rather than an unfinished feature.
            </p>
          </div>
        </div>

        <div className="space-y-3 text-sm text-ink-secondary">
          <p>
            A verification of the primary literature and tooling established the following. Of the
            21 metrics, 11 have exact documented definitions: cyclomatic, essential and design
            complexity are defined algorithmically in NIST Special Publication 500-235, and eight
            derived Halstead measures are given as formulas in Shepperd, Song, Sun &amp; Mair
            (IEEE TSE, 2013). Our data honours those published relationships to within the error
            rate that paper itself documents, and passes the invariant NIST offers as a tool
            conformance check — essential complexity is never exactly 2, in any of the 12,103
            training rows.
          </p>
          <p>
            But the four Halstead base counts —{' '}
            <span className="font-mono text-xs">uniq_Op</span>,{' '}
            <span className="font-mono text-xs">uniq_Opnd</span>,{' '}
            <span className="font-mono text-xs">total_Op</span>,{' '}
            <span className="font-mono text-xs">total_Opnd</span> — have{' '}
            <strong className="font-semibold text-ink">no documented counting rule</strong> for C
            or C++ in any authoritative source, including the metric vendor's own published
            glossary. All twelve Halstead features derive from those four. The original generating
            tool is proprietary with no available source, the NASA source code was never
            distributed with the datasets, and no published study validates an independent
            extractor against the original metrics per module.
          </p>
          <p>
            Two further cautions apply to the data itself. The PROMISE copies of these datasets
            carry substantially more referential-integrity violations than the NASA MDP originals,
            and the line-count metrics are all exactly zero for a sizeable share of modules —
            about a quarter of KC1 — while the code-line count is populated.
          </p>
          <p>
            The conclusion is therefore specific: an independently written extractor could target
            the <em>published</em> definitions, but it could not be shown to reproduce the
            <em> historical</em> ones. Supplying the metrics directly is the only route in this
            application whose inputs are the quantities the models were actually trained on.
          </p>
        </div>

        <div
          className="mt-5 flex items-start gap-3 rounded-lg border p-3.5"
          style={{ borderColor: 'var(--hairline)' }}
        >
          <FileCode2 className="mt-0.5 h-4 w-4 shrink-0 text-ink-muted" aria-hidden="true" />
          <p className="text-xs text-ink-secondary">
            <strong className="font-semibold text-ink">Not supported:</strong> uploading or pasting
            source code. There is no metric extractor in this application, and no page offers one.
          </p>
        </div>
      </Card>

      <Card className="mb-10">
        <div className="flex items-start gap-3">
          <BookOpen className="mt-0.5 h-5 w-5 shrink-0 text-ink-muted" aria-hidden="true" />
          <div>
            <h2 className="font-semibold text-ink">What a prediction here means</h2>
            <ul className="mt-2.5 space-y-2 text-sm text-ink-secondary">
              <li>
                It is the output of a frozen fitted model on the metrics you supplied, compared
                against a threshold fitted on that project's training data.
              </li>
              <li>
                It is <strong className="font-semibold text-ink">not</strong> a held-out test
                result. The published held-out results are on the performance page and were
                computed once, by the study, on sealed partitions.
              </li>
              <li>
                It carries no per-feature attribution, because the research artefacts contain no
                per-instance SHAP values for arbitrary inputs and none are invented.
              </li>
              <li>
                Its reliability outside the NASA/PROMISE metric definitions is unestablished — see
                the limitations above.
              </li>
            </ul>
          </div>
        </div>
      </Card>
    </>
  )
}
