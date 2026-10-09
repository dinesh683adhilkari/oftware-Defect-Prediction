/**
 * The 21 canonical metrics, grouped for the form.
 *
 * `CANONICAL_ORDER` is the order `sdp.datasets.CANONICAL_FEATURES` defines and
 * the fitted pipelines expect. The backend matches columns by name, so the form
 * order does not affect a prediction — but keeping the same order means the UI
 * speaks the same vocabulary as the research.
 *
 * Descriptions are the research package's own `FEATURE_DESCRIPTIONS`, repeated
 * here only as a fallback: at runtime the live text comes from
 * `GET /api/model-info`, so the backend stays the single source of truth.
 */

export const CANONICAL_ORDER = [
  'loc',
  'v(g)',
  'ev(g)',
  'iv(g)',
  'n',
  'v',
  'l',
  'd',
  'i',
  'e',
  'b',
  't',
  'lOCode',
  'lOComment',
  'lOBlank',
  'lOCodeAndComment',
  'uniq_Op',
  'uniq_Opnd',
  'total_Op',
  'total_Opnd',
  'branchCount',
] as const

export type FeatureName = (typeof CANONICAL_ORDER)[number]

export const FALLBACK_DESCRIPTIONS: Record<string, string> = {
  loc: "McCabe's line count of code",
  'v(g)': 'McCabe cyclomatic complexity',
  'ev(g)': 'McCabe essential complexity',
  'iv(g)': 'McCabe design complexity',
  n: 'Halstead total operators + operands (program length)',
  v: 'Halstead volume',
  l: 'Halstead program level',
  d: 'Halstead difficulty',
  i: 'Halstead intelligence content',
  e: 'Halstead effort',
  b: 'Halstead delivered-bugs estimate',
  t: 'Halstead time estimator (seconds)',
  lOCode: 'Halstead line count of executable code',
  lOComment: 'Halstead count of comment lines',
  lOBlank: 'Halstead count of blank lines',
  lOCodeAndComment: 'Lines containing both code and comment',
  uniq_Op: 'Number of unique operators',
  uniq_Opnd: 'Number of unique operands',
  total_Op: 'Total number of operators',
  total_Opnd: 'Total number of operands',
  branchCount: 'Number of branches in the flow graph',
}

/** Extra guidance shown beside the official description. */
export const HINTS: Record<string, string> = {
  'v(g)': 'Linearly independent paths through the flow graph: E − N + 2.',
  'ev(g)':
    'Cyclomatic complexity of the flow graph after structured primitives are collapsed. Always between 1 and v(g), and never exactly 2.',
  'iv(g)':
    'Cyclomatic complexity of the graph reduced to decisions that affect calls. Between 1 and v(g).',
  n: 'Equals total_Op + total_Opnd.',
  v: 'n × log₂(uniq_Op + uniq_Opnd).',
  l: 'Program level, the reciprocal of difficulty: 1 / d.',
  d: '(uniq_Op / 2) × (total_Opnd / uniq_Opnd).',
  i: 'Intelligence content: v / d.',
  e: 'Effort: v × d.',
  b: 'Delivered-bugs estimate: v / 3000.',
  t: 'Time estimator in seconds: e / 18.',
  loc: 'Lines containing code. Must be at least lOCode and at least lOCodeAndComment.',
  lOCode: 'Executable code lines, excluding lines that also carry a comment.',
  lOCodeAndComment: 'Lines carrying both code and a comment.',
  branchCount: 'Branches in the flow graph; typically 2 × v(g) − 1.',
}

export interface FeatureGroup {
  id: string
  title: string
  blurb: string
  features: FeatureName[]
}

export const FEATURE_GROUPS: FeatureGroup[] = [
  {
    id: 'mccabe',
    title: 'McCabe complexity',
    blurb: 'Measured on the module control-flow graph. A module is one C function or C++ method.',
    features: ['loc', 'v(g)', 'ev(g)', 'iv(g)', 'branchCount'],
  },
  {
    id: 'halstead-base',
    title: 'Halstead base counts',
    blurb: 'The four operator/operand counts, plus program length. Every derived measure follows from these.',
    features: ['uniq_Op', 'uniq_Opnd', 'total_Op', 'total_Opnd', 'n'],
  },
  {
    id: 'halstead-derived',
    title: 'Halstead derived measures',
    blurb: 'Arithmetic consequences of the base counts. The hints give each formula.',
    features: ['v', 'l', 'd', 'i', 'e', 'b', 't'],
  },
  {
    id: 'lines',
    title: 'Line counts',
    blurb: 'Line classification for the module.',
    features: ['lOCode', 'lOComment', 'lOBlank', 'lOCodeAndComment'],
  },
]

/** Metrics that cannot sensibly be negative — all 21, in practice. */
export const NON_NEGATIVE: ReadonlySet<string> = new Set(CANONICAL_ORDER)

/** Metrics the datasets store as whole counts. */
export const INTEGER_METRICS: ReadonlySet<string> = new Set([
  'loc',
  'v(g)',
  'ev(g)',
  'iv(g)',
  'lOCode',
  'lOComment',
  'lOBlank',
  'lOCodeAndComment',
  'uniq_Op',
  'uniq_Opnd',
  'total_Op',
  'total_Opnd',
  'branchCount',
])

/**
 * A SYNTHETIC example module — invented for demonstration, not drawn from any
 * dataset row, training or test.
 *
 * The values satisfy the published Halstead identities (Shepperd et al. 2013,
 * IEEE TSE, rules 10 and 13–18) and the McCabe bounds from NIST SP 500-235, so
 * loading it shows a self-consistent vector rather than arbitrary numbers:
 *
 *   n = total_Op + total_Opnd          180 = 100 + 80
 *   v = n·log₂(uniq_Op + uniq_Opnd)    930.59 = 180·log₂(36)
 *   d = (uniq_Op/2)(total_Opnd/uniq_Opnd)   25.45 = 7 × (80/22)
 *   l = 1/d, i = v/d, e = v·d, b = v/3000, t = e/18
 *   branchCount = 2·v(g) − 1,  1 ≤ ev(g), iv(g) ≤ v(g)
 */
export const SYNTHETIC_EXAMPLE: Record<FeatureName, number> = {
  loc: 39,
  'v(g)': 7,
  'ev(g)': 1,
  'iv(g)': 5,
  n: 180,
  v: 930.59,
  l: 0.04,
  d: 25.45,
  i: 36.56,
  e: 23688.6,
  b: 0.31,
  t: 1316.03,
  lOCode: 38,
  lOComment: 4,
  lOBlank: 6,
  lOCodeAndComment: 1,
  uniq_Op: 14,
  uniq_Opnd: 22,
  total_Op: 100,
  total_Opnd: 80,
  branchCount: 13,
}
