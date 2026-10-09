/**
 * Tests for the reporting pages and the API client.
 *
 * The point of these: published research numbers must be rendered as published,
 * absent values must render as a dash rather than a zero, and a backend failure
 * must never degrade into a plausible-looking figure.
 */
import { render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import type { ReactElement } from 'react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { ApiError, api } from '../lib/api'
import { Dashboard } from '../pages/Dashboard'
import { Explainability } from '../pages/Explainability'
import { Methodology } from '../pages/Methodology'
import { Performance } from '../pages/Performance'
import * as fixtures from './fixtures'

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
}

function routes(map: Record<string, unknown>, status = 200) {
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input)
      for (const [fragment, body] of Object.entries(map)) {
        if (url.includes(fragment)) return json(body, status)
      }
      return json({ detail: 'not found' }, 404)
    }),
  )
}

function renderPage(element: ReactElement) {
  return render(<MemoryRouter>{element}</MemoryRouter>)
}

beforeEach(() => {
  vi.unstubAllGlobals()
})

describe('Dashboard', () => {
  it('shows health, the model family and the five datasets', async () => {
    routes({ '/api/health': fixtures.health, '/api/model-info': fixtures.modelInfo })
    renderPage(<Dashboard />)

    expect(await screen.findByText('Healthy')).toBeInTheDocument()
    expect(screen.getByText('random forest')).toBeInTheDocument()
    expect(screen.getByText('CM1 · JM1 · KC1 · KC2 · PC1')).toBeInTheDocument()
    expect(screen.getByText('21')).toBeInTheDocument()
  })

  it('surfaces a backend outage instead of rendering figures', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => {
        throw new TypeError('Failed to fetch')
      }),
    )
    renderPage(<Dashboard />)

    expect(await screen.findAllByText('Backend unavailable')).not.toHaveLength(0)
    expect(screen.queryByText('Healthy')).not.toBeInTheDocument()
  })
})

describe('Performance', () => {
  it('renders the published held-out figures as recorded', async () => {
    routes({
      '/api/final-results': fixtures.finalResults,
      '/api/global-selection': fixtures.globalSelection,
    })
    renderPage(<Performance />)

    expect((await screen.findAllByText(/final held-out evaluation/i)).length)
      .toBeGreaterThan(0)
    // AP 0.23557... formatted to three places. It appears in both the summary
    // table and the per-project tile, so all matches are accepted.
    expect((await screen.findAllByText('0.236')).length).toBeGreaterThan(0)
    expect(screen.getByText('2.38×')).toBeInTheDocument()
    expect(screen.getByText('0.777')).toBeInTheDocument()
  })

  it('states that the results are not recomputed here', async () => {
    routes({
      '/api/final-results': fixtures.finalResults,
      '/api/global-selection': fixtures.globalSelection,
    })
    renderPage(<Performance />)

    expect(await screen.findByText('final_held_out_test')).toBeInTheDocument()
    expect(screen.getByText('no')).toBeInTheDocument()
  })

  it('marks the selected model family', async () => {
    routes({
      '/api/final-results': fixtures.finalResults,
      '/api/global-selection': fixtures.globalSelection,
    })
    renderPage(<Performance />)

    expect(await screen.findByText('Selected')).toBeInTheDocument()
    expect(screen.getByText('0.4556')).toBeInTheDocument()
  })

  it('renders a dash, not a zero, where the artefact has no value', async () => {
    const sparse = structuredClone(fixtures.finalResults)
    sparse.datasets[0].metrics.roc_auc = null
    sparse.datasets[0].metrics.mcc = null
    routes({
      '/api/final-results': sparse,
      '/api/global-selection': fixtures.globalSelection,
    })
    renderPage(<Performance />)

    await screen.findAllByText('0.236')
    expect(screen.getAllByText('—').length).toBeGreaterThan(0)
    expect(screen.queryByText('0.000')).not.toBeInTheDocument()
  })

  it('shows an explicit empty state when the artefact has no rows', async () => {
    routes({
      '/api/final-results': { ...fixtures.finalResults, datasets: [] },
      '/api/global-selection': fixtures.globalSelection,
    })
    renderPage(<Performance />)

    expect(await screen.findByText(/no figures are substituted/i)).toBeInTheDocument()
  })
})

describe('Explainability', () => {
  it('shows the Phase 10 SHAP importances with their provenance', async () => {
    routes({ '/api/explainability/': fixtures.explainability })
    renderPage(<Explainability />)

    expect(await screen.findByText(/feature importance — CM1/i)).toBeInTheDocument()
    expect(screen.getByText('TreeExplainer')).toBeInTheDocument()
    expect(screen.getByText('0.52.0')).toBeInTheDocument()
    expect(screen.getByText('0.03023')).toBeInTheDocument()
  })

  it('states that the values are training-partition, not test', async () => {
    routes({ '/api/explainability/': fixtures.explainability })
    renderPage(<Explainability />)

    expect(
      await screen.findByText(/global, training-partition explanations/i),
    ).toBeInTheDocument()
    expect(screen.getByText(/per-prediction explanations are not available/i)).toBeInTheDocument()
  })

  it('reports a missing artefact rather than inventing attributions', async () => {
    routes({ '/api/explainability/': { detail: 'no explainability artefact for KC2' } }, 404)
    renderPage(<Explainability />)

    expect(await screen.findByRole('alert')).toHaveTextContent(/no explainability artefact/i)
    expect(screen.queryByText('Attribution table')).not.toBeInTheDocument()
  })
})

describe('Methodology', () => {
  it('does not claim source-code extraction is supported', async () => {
    routes({ '/api/model-info': fixtures.modelInfo })
    renderPage(<Methodology />)

    expect(
      await screen.findByText(/uploading or pasting\s+source code/i),
    ).toBeInTheDocument()
    expect(
      screen.getByText(/no metric extractor in this application/i),
    ).toBeInTheDocument()
  })

  it('separates global family selection from per-project fitting', async () => {
    routes({ '/api/model-info': fixtures.modelInfo })
    renderPage(<Methodology />)

    expect(await screen.findByText(/one family chosen globally/i)).toBeInTheDocument()
    expect(screen.getByText(/each project fitted separately/i)).toBeInTheDocument()
  })

  it("does not assert a language for CM1", async () => {
    routes({ '/api/model-info': fixtures.modelInfo })
    renderPage(<Methodology />)

    expect(
      await screen.findByText('Not established in the repository'),
    ).toBeInTheDocument()
  })
})

describe('API client', () => {
  it('summarises a FastAPI 422 body into readable text and field names', async () => {
    routes(
      {
        '/api/predict-metrics': {
          detail: [
            { loc: ['body', 'metrics'], msg: 'Value error, missing 1 required metric(s): loc' },
          ],
        },
      },
      422,
    )

    await expect(api.predictMetrics('CM1', {})).rejects.toMatchObject({
      status: 422,
      fields: ['metrics'],
    })
    await expect(api.predictMetrics('CM1', {})).rejects.toThrow(/missing 1 required metric/)
  })

  it('reports an unreachable backend as an offline ApiError', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => {
        throw new TypeError('Failed to fetch')
      }),
    )

    const failure = await api.health().catch((cause) => cause)
    expect(failure).toBeInstanceOf(ApiError)
    expect((failure as ApiError).isOffline).toBe(true)
    expect((failure as ApiError).message).toMatch(/cannot reach the prediction service/i)
  })

  it('hides server internals behind a generic message on a 500', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(
        async () =>
          new Response('Traceback (most recent call last): C:\\path\\to\\app.py', {
            status: 500,
          }),
      ),
    )

    const failure = (await api.health().catch((cause) => cause)) as ApiError
    expect(failure.status).toBe(500)
    expect(failure.message).toBe('The server could not complete the request.')
    expect(failure.message).not.toMatch(/Traceback|[A-Z]:\\/)
  })

  it('rejects a malformed non-JSON success response', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response('<html>not json</html>', { status: 200 })),
    )

    await expect(api.health()).rejects.toThrow(/malformed response/i)
  })

  it('posts to the documented endpoint with a JSON content type', async () => {
    const spy = vi.fn(async () => json(fixtures.prediction))
    vi.stubGlobal('fetch', spy)

    await api.predictMetrics('CM1', { loc: 1 })

    await waitFor(() => expect(spy).toHaveBeenCalledTimes(1))
    const [url, init] = spy.mock.calls[0] as unknown as [string, RequestInit]
    expect(String(url)).toContain('/api/predict-metrics')
    expect(init.method).toBe('POST')
    expect((init.headers as Record<string, string>)['Content-Type']).toBe('application/json')
  })
})
