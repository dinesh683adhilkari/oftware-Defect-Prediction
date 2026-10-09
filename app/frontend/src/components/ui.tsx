/** Small shared pieces: surfaces, headings, states, tooltips, tiles. */
import { AlertCircle, AlertTriangle, CheckCircle2, Info, Loader2, WifiOff } from 'lucide-react'
import type { ReactNode } from 'react'
import { useId, useState } from 'react'
import { ApiError } from '../lib/api'
import { DASH } from '../lib/format'

export function Card({
  children,
  className = '',
}: {
  children: ReactNode
  className?: string
}) {
  return (
    <section
      className={`rounded-xl border bg-surface p-5 ${className}`}
      style={{ borderColor: 'var(--hairline)' }}
    >
      {children}
    </section>
  )
}

export function SectionTitle({
  title,
  hint,
  right,
}: {
  title: string
  hint?: string
  right?: ReactNode
}) {
  return (
    <div className="mb-4 flex items-start justify-between gap-4">
      <div>
        <h2 className="text-base font-semibold text-ink">{title}</h2>
        {hint ? <p className="mt-1 max-w-2xl text-sm text-ink-secondary">{hint}</p> : null}
      </div>
      {right}
    </div>
  )
}

export function PageHeader({
  title,
  subtitle,
  children,
}: {
  title: string
  subtitle?: string
  children?: ReactNode
}) {
  return (
    <header className="mb-7">
      <h1 className="text-2xl font-semibold tracking-tight text-ink">{title}</h1>
      {subtitle ? <p className="mt-2 max-w-3xl text-ink-secondary">{subtitle}</p> : null}
      {children}
    </header>
  )
}

export function Spinner({ label = 'Loading' }: { label?: string }) {
  return (
    <div role="status" aria-live="polite" className="flex items-center gap-2 text-ink-secondary">
      <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
      <span className="text-sm">{label}</span>
    </div>
  )
}

/** Error surface. Renders the backend's own message; never a stack trace. */
export function ErrorNotice({
  error,
  onRetry,
}: {
  error: unknown
  onRetry?: () => void
}) {
  const api = error instanceof ApiError ? error : null
  const offline = api?.isOffline ?? false
  const message =
    api?.message ??
    (error instanceof Error ? error.message : 'Something went wrong. Please try again.')

  return (
    <div
      role="alert"
      className="rounded-xl border p-4"
      style={{ borderColor: 'var(--critical)', background: 'var(--surface)' }}
    >
      <div className="flex items-start gap-3">
        {offline ? (
          <WifiOff className="mt-0.5 h-5 w-5 shrink-0" style={{ color: 'var(--critical)' }} aria-hidden="true" />
        ) : (
          <AlertCircle className="mt-0.5 h-5 w-5 shrink-0" style={{ color: 'var(--critical)' }} aria-hidden="true" />
        )}
        <div className="min-w-0 flex-1">
          <p className="font-medium text-ink">
            {offline ? 'Backend unavailable' : api?.status === 422 ? 'Request rejected' : 'Request failed'}
          </p>
          <p className="mt-1 text-sm break-words text-ink-secondary">{message}</p>
          {api && api.fields.length > 0 ? (
            <p className="mt-2 text-xs text-ink-muted">
              Fields: <span className="font-mono">{api.fields.join(', ')}</span>
            </p>
          ) : null}
          {onRetry ? (
            <button
              type="button"
              onClick={onRetry}
              className="mt-3 rounded-lg border px-3 py-1.5 text-sm font-medium text-ink hover:bg-accent-wash"
              style={{ borderColor: 'var(--hairline)' }}
            >
              Try again
            </button>
          ) : null}
        </div>
      </div>
    </div>
  )
}

/** Status chip. Colour never carries the meaning alone — icon plus label do. */
export function StatusBadge({
  tone,
  children,
}: {
  tone: 'good' | 'warning' | 'critical' | 'neutral'
  children: ReactNode
}) {
  const colour =
    tone === 'good'
      ? 'var(--good)'
      : tone === 'warning'
        ? 'var(--warning)'
        : tone === 'critical'
          ? 'var(--critical)'
          : 'var(--ink-muted)'
  const Icon = tone === 'good' ? CheckCircle2 : tone === 'neutral' ? Info : AlertTriangle

  return (
    <span
      className="inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-medium"
      style={{ borderColor: 'var(--hairline)', color: 'var(--ink)' }}
    >
      <Icon className="h-3.5 w-3.5" style={{ color: colour }} aria-hidden="true" />
      {children}
    </span>
  )
}

/** A labelled figure. `value` is pre-formatted so a dash can mean "absent". */
export function MetricTile({
  label,
  value,
  caption,
  emphasis = false,
}: {
  label: string
  value: string
  caption?: string
  emphasis?: boolean
}) {
  return (
    <div
      className="rounded-xl border p-4"
      style={{
        borderColor: 'var(--hairline)',
        background: emphasis ? 'var(--accent-wash)' : 'var(--surface-raised)',
      }}
    >
      <p className="text-xs font-medium tracking-wide text-ink-muted uppercase">{label}</p>
      <p className="nums mt-1.5 text-2xl font-semibold text-ink">{value}</p>
      {caption ? <p className="mt-1 text-xs text-ink-secondary">{caption}</p> : null}
    </div>
  )
}

/** Keyboard- and pointer-accessible description popover. */
export function InfoTip({ text, label }: { text: string; label: string }) {
  const [open, setOpen] = useState(false)
  const id = useId()

  return (
    <span className="relative inline-flex">
      <button
        type="button"
        aria-label={`About ${label}`}
        aria-describedby={open ? id : undefined}
        aria-expanded={open}
        onClick={() => setOpen((value) => !value)}
        onMouseEnter={() => setOpen(true)}
        onMouseLeave={() => setOpen(false)}
        onFocus={() => setOpen(true)}
        onBlur={() => setOpen(false)}
        className="text-ink-muted hover:text-ink"
      >
        <Info className="h-3.5 w-3.5" aria-hidden="true" />
      </button>
      {open ? (
        <span
          id={id}
          role="tooltip"
          className="absolute bottom-full left-1/2 z-20 mb-2 w-60 -translate-x-1/2 rounded-lg border p-2.5 text-xs leading-relaxed shadow-lg"
          style={{
            borderColor: 'var(--hairline)',
            background: 'var(--surface-raised)',
            color: 'var(--ink-secondary)',
          }}
        >
          {text}
        </span>
      ) : null}
    </span>
  )
}

/** Shown where a research artefact genuinely has nothing to display. */
export function EmptyState({ children }: { children: ReactNode }) {
  return (
    <p className="rounded-lg border border-dashed p-4 text-sm text-ink-secondary" style={{ borderColor: 'var(--hairline)' }}>
      {children}
    </p>
  )
}

export function Th({ children, align = 'left' }: { children?: ReactNode; align?: 'left' | 'right' }) {
  return (
    <th
      scope="col"
      className={`whitespace-nowrap border-b px-3 py-2 text-xs font-semibold tracking-wide text-ink-muted uppercase ${
        align === 'right' ? 'text-right' : 'text-left'
      }`}
      style={{ borderColor: 'var(--hairline)' }}
    >
      {children}
    </th>
  )
}

export function Td({
  children,
  align = 'left',
  mono = false,
}: {
  children: ReactNode
  align?: 'left' | 'right'
  mono?: boolean
}) {
  return (
    <td
      className={`border-b px-3 py-2 text-sm text-ink ${align === 'right' ? 'nums text-right' : ''} ${
        mono ? 'font-mono text-xs' : ''
      }`}
      style={{ borderColor: 'var(--hairline)' }}
    >
      {children ?? DASH}
    </td>
  )
}
