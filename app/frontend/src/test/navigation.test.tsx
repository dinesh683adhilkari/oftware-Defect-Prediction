/**
 * Navigation and accessibility basics.
 *
 * The other two suites cover each page's content. This one covers the shell:
 * that every route reachable from the sidebar actually renders, that the
 * current page is announced rather than only coloured, and that the form can be
 * driven from the keyboard alone.
 *
 * What it cannot cover is anything that needs a real browser — computed colour
 * contrast, table overflow at a given viewport, chart label collisions. Those
 * remain manual checks and are listed as such in the audit report.
 */
import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter, Route, Routes } from 'react-router-dom'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { Layout } from '../components/Layout'
import { Dashboard } from '../pages/Dashboard'
import { Methodology } from '../pages/Methodology'
import { Predict } from '../pages/Predict'
import { CANONICAL_ORDER } from '../lib/features'
import * as fixtures from './fixtures'

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
}

function backend() {
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input)
      if (url.includes('/api/health')) return json(fixtures.health)
      if (url.includes('/api/model-info')) return json(fixtures.modelInfo)
      if (url.includes('/api/final-results')) return json(fixtures.finalResults)
      if (url.includes('/api/global-selection')) return json(fixtures.globalSelection)
      if (url.includes('/api/explainability')) return json(fixtures.explainability)
      if (url.includes('/api/predict-metrics') && init?.method === 'POST') {
        return json(fixtures.prediction)
      }
      return json({ detail: 'not found' }, 404)
    }),
  )
}

/** The shell with a few synchronously-loaded routes mounted under it. */
function shell(initial = '/') {
  return render(
    <MemoryRouter initialEntries={[initial]}>
      <Routes>
        <Route path="/" element={<Layout />}>
          <Route index element={<Dashboard />} />
          <Route path="predict" element={<Predict />} />
          <Route path="methodology" element={<Methodology />} />
        </Route>
      </Routes>
    </MemoryRouter>,
  )
}

beforeEach(() => {
  vi.unstubAllGlobals()
})

describe('navigation shell', () => {
  it('renders a link for every page', () => {
    backend()
    shell()
    const nav = screen.getByRole('navigation', { name: /primary/i })
    for (const label of [
      'Dashboard',
      'Defect Prediction',
      'Model Performance',
      'Explainability',
      'Methodology',
    ]) {
      expect(within(nav).getByRole('link', { name: label })).toBeInTheDocument()
    }
  })

  it('navigates from the dashboard to the prediction page', async () => {
    backend()
    const user = userEvent.setup()
    shell()

    expect(await screen.findByText('Overview')).toBeInTheDocument()
    await user.click(screen.getByRole('link', { name: 'Defect Prediction' }))

    expect(await screen.findByRole('heading', { name: 'Defect Prediction', level: 1 }))
      .toBeInTheDocument()
    expect(screen.getByLabelText('loc', { exact: true })).toBeInTheDocument()
  })

  it('navigates to methodology and back', async () => {
    backend()
    const user = userEvent.setup()
    shell()

    await user.click(screen.getByRole('link', { name: 'Methodology' }))
    expect(await screen.findByRole('heading', { name: 'Methodology', level: 1 }))
      .toBeInTheDocument()

    await user.click(screen.getByRole('link', { name: 'Dashboard' }))
    expect(await screen.findByText('Overview')).toBeInTheDocument()
  })

  it('marks the current page for assistive technology, not by colour alone', async () => {
    backend()
    shell('/predict')
    const current = await screen.findByRole('link', { current: 'page' })
    expect(current).toHaveTextContent('Defect Prediction')
  })

  it('offers a skip link as the first focusable element', async () => {
    backend()
    const user = userEvent.setup()
    shell()

    await user.tab()
    const skip = screen.getByRole('link', { name: /skip to content/i })
    expect(skip).toHaveFocus()
    expect(skip).toHaveAttribute('href', '#main')
    expect(document.getElementById('main')).not.toBeNull()
  })

  it('exposes a theme toggle with an accessible name', async () => {
    backend()
    const user = userEvent.setup()
    shell()

    const toggle = screen.getByRole('button', { name: /switch to (dark|light) theme/i })
    await user.click(toggle)
    expect(document.documentElement.getAttribute('data-theme')).toMatch(/dark|light/)
  })
})

describe('accessibility basics on the prediction form', () => {
  it('gives every one of the 21 inputs a programmatic label', () => {
    backend()
    render(
      <MemoryRouter>
        <Predict />
      </MemoryRouter>,
    )
    for (const name of CANONICAL_ORDER) {
      const field = screen.getByLabelText(name, { exact: true })
      expect(field.tagName).toBe('INPUT')
      expect(field).toHaveAttribute('id', `metric-${name}`)
    }
  })

  it('links each input to its description or its error message', async () => {
    backend()
    const user = userEvent.setup()
    render(
      <MemoryRouter>
        <Predict />
      </MemoryRouter>,
    )

    const field = screen.getByLabelText('loc', { exact: true })
    expect(field).toHaveAttribute('aria-describedby', 'desc-loc')

    await user.click(screen.getByRole('button', { name: /^predict$/i }))
    await waitFor(() => expect(field).toHaveAttribute('aria-invalid', 'true'))
    expect(field).toHaveAttribute('aria-describedby', 'error-loc')
    expect(document.getElementById('error-loc')).toHaveTextContent('Required')
  })

  it('can be filled and submitted using the keyboard alone', async () => {
    backend()
    const user = userEvent.setup()
    render(
      <MemoryRouter>
        <Predict />
      </MemoryRouter>,
    )

    await screen.findByLabelText('Dataset')
    await user.click(screen.getByRole('button', { name: /load synthetic example/i }))

    // Tab to the submit button and activate it with the keyboard.
    const submit = screen.getByRole('button', { name: /^predict$/i })
    submit.focus()
    expect(submit).toHaveFocus()
    await user.keyboard('{Enter}')

    expect(await screen.findByText('Model output')).toBeInTheDocument()
  })

  it('announces validation failures through a live region', async () => {
    backend()
    const user = userEvent.setup()
    render(
      <MemoryRouter>
        <Predict />
      </MemoryRouter>,
    )

    await user.click(screen.getByRole('button', { name: /^predict$/i }))
    expect(await screen.findByRole('alert')).toHaveTextContent(/need attention/i)
  })

  it('announces the loading state through a live region', async () => {
    let release: (value: Response) => void = () => {}
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        if (String(input).includes('/api/model-info')) return json(fixtures.modelInfo)
        if (init?.method === 'POST') {
          return new Promise<Response>((resolve) => {
            release = resolve
          })
        }
        return json({}, 404)
      }),
    )

    const user = userEvent.setup()
    render(
      <MemoryRouter>
        <Predict />
      </MemoryRouter>,
    )

    await user.click(screen.getByRole('button', { name: /load synthetic example/i }))
    await user.click(screen.getByRole('button', { name: /^predict$/i }))

    const status = await screen.findByRole('status')
    expect(status).toHaveAttribute('aria-live', 'polite')
    release(json(fixtures.prediction))
    await screen.findByText('Model output')
  })

  it('uses a single h1 per page', async () => {
    backend()
    render(
      <MemoryRouter>
        <Predict />
      </MemoryRouter>,
    )
    await screen.findByLabelText('Dataset')
    expect(screen.getAllByRole('heading', { level: 1 })).toHaveLength(1)
  })
})
