/** Number formatting. A missing value renders as an em dash, never as 0. */

export const DASH = '—'

export function num(value: number | null | undefined, places = 3): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return DASH
  return value.toFixed(places)
}

export function pct(value: number | null | undefined, places = 1): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return DASH
  return `${(value * 100).toFixed(places)}%`
}

export function count(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return DASH
  return value.toLocaleString('en-US')
}

export function lift(value: number | null | undefined, places = 2): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return DASH
  return `${value.toFixed(places)}×`
}

/** Short hash for display; the full value stays in the title attribute. */
export function shortHash(value: string | null | undefined, chars = 12): string {
  if (!value) return DASH
  return value.slice(0, chars)
}

export function prettyConfig(config: Record<string, unknown>): string {
  const entries = Object.entries(config)
  if (!entries.length) return DASH
  return entries
    .map(([key, value]) => `${key}=${value === null ? 'none' : String(value)}`)
    .join(', ')
}
