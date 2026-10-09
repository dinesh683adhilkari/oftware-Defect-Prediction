/**
 * Chart primitives.
 *
 * Colour follows the validated reference palette: categorical slots 1 and 2 for
 * the two-series chart, a single blue hue for single-series charts. Both modes
 * are read from CSS custom properties so the dark values are the ones stepped
 * for the dark surface rather than an automatic flip.
 *
 * Every chart here ships a hover tooltip, a legend when it has two or more
 * series, and sits beside a table of the same numbers — so identity is never
 * carried by colour alone.
 */
import type { ReactNode } from 'react'

export const GRID = 'var(--grid)'
export const AXIS = 'var(--axis)'
export const MUTED = 'var(--ink-muted)'
export const SERIES_1 = 'var(--series-1)'
export const SERIES_2 = 'var(--series-2)'
export const SERIES_1_SOFT = 'var(--series-1-soft)'

export interface TooltipRow {
  name: string
  value: string
  colour?: string
}

/** Shared tooltip shell: surface tokens, hairline ring, ink text. */
export function TooltipShell({ title, rows }: { title: string; rows: TooltipRow[] }) {
  return (
    <div
      className="rounded-lg border px-3 py-2 text-xs shadow-lg"
      style={{
        borderColor: 'var(--hairline)',
        background: 'var(--surface-raised)',
        color: 'var(--ink)',
      }}
    >
      <p className="mb-1 font-semibold">{title}</p>
      {rows.map((row) => (
        <p key={row.name} className="flex items-center gap-2">
          {row.colour ? (
            <span
              aria-hidden="true"
              className="inline-block h-2 w-2 shrink-0 rounded-sm"
              style={{ background: row.colour }}
            />
          ) : null}
          <span className="text-ink-secondary">{row.name}</span>
          <span className="nums ml-auto font-medium">{row.value}</span>
        </p>
      ))}
    </div>
  )
}

/** Legend swatches, always rendered when a chart carries two or more series. */
export function Legend({ items }: { items: { label: string; colour: string }[] }) {
  return (
    <ul className="mb-3 flex flex-wrap gap-x-5 gap-y-1.5">
      {items.map((item) => (
        <li key={item.label} className="flex items-center gap-2 text-xs text-ink-secondary">
          <span
            aria-hidden="true"
            className="inline-block h-2.5 w-2.5 rounded-sm"
            style={{ background: item.colour }}
          />
          {item.label}
        </li>
      ))}
    </ul>
  )
}

export function ChartFrame({
  title,
  caption,
  children,
}: {
  title: string
  caption?: string
  children: ReactNode
}) {
  return (
    <figure className="m-0">
      <figcaption className="mb-3">
        <h3 className="text-sm font-semibold text-ink">{title}</h3>
        {caption ? <p className="mt-1 text-xs text-ink-secondary">{caption}</p> : null}
      </figcaption>
      {children}
    </figure>
  )
}
