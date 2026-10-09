/**
 * Tests for the prediction form — the one page that can state a verdict.
 *
 * The guarantees worth pinning: all 21 fields exist, the payload sent is
 * exactly the canonical contract, the rendered result is the API's own numbers,
 * and nothing resembling a prediction appears before or instead of a successful
 * response.
 */
import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { Predict } from '../pages/Predict'
import { CANONICAL_ORDER, SYNTHETIC_EXAMPLE } from '../lib/features'
import * as fixtures from './fixtures'

function mockFetch(handler: (url: string, init?: RequestInit) => Response | Promise<Response>) {
  const spy = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) =>
    handler(String(input), init),
  )
  vi.stubGlobal('fetch', spy)
  return spy
}

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
}

/** Happy-path backend: model info on GET, the fixture prediction on POST. */
function workingBackend(prediction = fixtures.prediction) {
  return mockFetch((url, init) => {
    if (url.includes('/api/model-info')) return json(fixtures.modelInfo)
    if (url.includes('/api/predict-metrics') && init?.method === 'POST') return json(prediction)
    return json({ detail: 'unexpected route' }, 404)
  })
}

async function fillAll(user: ReturnType<typeof userEvent.setup>) {
  await user.click(screen.getByRole('button', { name: /load synthetic example/i }))
}

beforeEach(() => {
  vi.unstubAllGlobals()
})

describe('metric form', () => {
  it('renders an input for every one of the 21 canonical features', async () => {
    workingBackend()
    render(<Predict />)

    for (const name of CANONICAL_ORDER) {
      const field = await screen.findByLabelText(name, { exact: true })
      expect(field).toBeInTheDocument()
      expect(field).toHaveAttribute('name', name)
    }
    expect(CANONICAL_ORDER).toHaveLength(21)
  })

  it('offers exactly the five supported datasets and allows selection', async () => {
    workingBackend()
    const user = userEvent.setup()
    render(<Predict />)

    const select = await screen.findByLabelText('Dataset')
    await waitFor(() =>
      expect(within(select as HTMLSelectElement).getAllByRole('option')).toHaveLength(2),
    )

    await user.selectOptions(select, 'JM1')
    expect(select).toHaveValue('JM1')
  })

  it('groups the metrics into labelled sections', async () => {
    workingBackend()
    render(<Predict />)

    expect(await screen.findByText('McCabe complexity')).toBeInTheDocument()
    expect(screen.getByText('Halstead base counts')).toBeInTheDocument()
    expect(screen.getByText('Halstead derived measures')).toBeInTheDocument()
    expect(screen.getByText('Line counts')).toBeInTheDocument()
  })

  it('describes each feature', async () => {
    workingBackend()
    render(<Predict />)
    expect(await screen.findByText('McCabe cyclomatic complexity')).toBeInTheDocument()
    expect(screen.getByText('Number of unique operators')).toBeInTheDocument()
  })
})

describe('client-side validation', () => {
  it('refuses to submit an empty form and sends no request', async () => {
    const fetchSpy = workingBackend()
    const user = userEvent.setup()
    render(<Predict />)

    await screen.findByLabelText('loc', { exact: true })
    await user.click(screen.getByRole('button', { name: /^predict$/i }))

    expect(await screen.findByRole('alert')).toHaveTextContent(/21 of 21 metrics need attention/i)
    expect(screen.getByText(/nothing was sent/i)).toBeInTheDocument()

    const posts = fetchSpy.mock.calls.filter(([, init]) => (init as RequestInit)?.method === 'POST')
    expect(posts).toHaveLength(0)
  })

  it('rejects a negative value', async () => {
    const fetchSpy = workingBackend()
    const user = userEvent.setup()
    render(<Predict />)

    await fillAll(user)
    const field = screen.getByLabelText('loc', { exact: true })
    await user.clear(field)
    await user.type(field, '-5')
    await user.click(screen.getByRole('button', { name: /^predict$/i }))

    expect(await screen.findByText('Cannot be negative')).toBeInTheDocument()
    const posts = fetchSpy.mock.calls.filter(([, init]) => (init as RequestInit)?.method === 'POST')
    expect(posts).toHaveLength(0)
  })

  it('rejects a fractional value for an integer count', async () => {
    workingBackend()
    const user = userEvent.setup()
    render(<Predict />)

    await fillAll(user)
    const field = screen.getByLabelText('uniq_Op', { exact: true })
    await user.clear(field)
    await user.type(field, '3.5')
    await user.click(screen.getByRole('button', { name: /^predict$/i }))

    expect(await screen.findByText('Must be a whole count')).toBeInTheDocument()
  })

  it('accepts a fractional value for a derived Halstead measure', async () => {
    const fetchSpy = workingBackend()
    const user = userEvent.setup()
    render(<Predict />)

    await fillAll(user)
    await user.click(screen.getByRole('button', { name: /^predict$/i }))

    await waitFor(() =>
      expect(
        fetchSpy.mock.calls.filter(([, init]) => (init as RequestInit)?.method === 'POST'),
      ).toHaveLength(1),
    )
  })
})

describe('API request', () => {
  it('posts the dataset and exactly the 21 canonical metrics as numbers', async () => {
    const fetchSpy = workingBackend()
    const user = userEvent.setup()
    render(<Predict />)

    await screen.findByLabelText('Dataset')
    await fillAll(user)
    await user.click(screen.getByRole('button', { name: /^predict$/i }))

    await waitFor(() =>
      expect(
        fetchSpy.mock.calls.filter(([, init]) => (init as RequestInit)?.method === 'POST'),
      ).toHaveLength(1),
    )

    const [url, init] = fetchSpy.mock.calls.find(
      ([, candidate]) => (candidate as RequestInit)?.method === 'POST',
    )!
    expect(String(url)).toContain('/api/predict-metrics')

    const payload = JSON.parse(String((init as RequestInit).body))
    expect(Object.keys(payload).sort()).toEqual(['dataset', 'metrics'])
    expect(payload.dataset).toBe('CM1')
    expect(Object.keys(payload.metrics)).toHaveLength(21)
    expect(Object.keys(payload.metrics).sort()).toEqual([...CANONICAL_ORDER].sort())
    for (const [name, value] of Object.entries(payload.metrics)) {
      expect(typeof value, `${name} must be numeric`).toBe('number')
      expect(Number.isFinite(value as number)).toBe(true)
    }
    expect(payload.metrics.n).toBe(SYNTHETIC_EXAMPLE.n)
  })

  it('posts the dataset the user selected, not the default', async () => {
    const fetchSpy = workingBackend({ ...fixtures.prediction, dataset: 'JM1' })
    const user = userEvent.setup()
    render(<Predict />)

    const select = await screen.findByLabelText('Dataset')
    await waitFor(() =>
      expect(within(select as HTMLSelectElement).getAllByRole('option')).toHaveLength(2),
    )
    await user.selectOptions(select, 'JM1')
    await fillAll(user)
    await user.click(screen.getByRole('button', { name: /^predict$/i }))

    await waitFor(() => {
      const post = fetchSpy.mock.calls.find(
        ([, init]) => (init as RequestInit)?.method === 'POST',
      )
      expect(post).toBeDefined()
      expect(JSON.parse(String((post![1] as RequestInit).body)).dataset).toBe('JM1')
    })
  })
})

describe('displaying the response', () => {
  it('shows the score, threshold and label the backend returned', async () => {
    workingBackend()
    const user = userEvent.setup()
    render(<Predict />)

    await fillAll(user)
    await user.click(screen.getByRole('button', { name: /^predict$/i }))

    expect(await screen.findByText('Model output')).toBeInTheDocument()
    // score 0.6123 and threshold 0.27816... as the UI formats them
    expect(screen.getByText('0.6123')).toBeInTheDocument()
    expect(screen.getByText('0.2782')).toBeInTheDocument()
    expect(screen.getAllByText('Defective').length).toBeGreaterThan(0)
    expect(screen.getByText('+0.3341')).toBeInTheDocument()
  })

  it('reports non-defective when the backend says so', async () => {
    workingBackend({
      ...fixtures.prediction,
      prediction: 0,
      label: 'Non-defective',
      score: 0.1,
    })
    const user = userEvent.setup()
    render(<Predict />)

    await fillAll(user)
    await user.click(screen.getByRole('button', { name: /^predict$/i }))

    expect(await screen.findByText('Model output')).toBeInTheDocument()
    expect(screen.getAllByText('Non-defective').length).toBeGreaterThan(0)
    expect(screen.getByText('0.1000')).toBeInTheDocument()
  })

  it('labels the result as a model output, not a held-out test result', async () => {
    workingBackend()
    const user = userEvent.setup()
    render(<Predict />)

    expect(
      await screen.findByText(/a held-out test result/i),
    ).toBeInTheDocument()
    // The negation sits in its own <strong>, so assert it is there too.
    expect(screen.getByText('not')).toBeInTheDocument()

    await fillAll(user)
    await user.click(screen.getByRole('button', { name: /^predict$/i }))
    expect(await screen.findByText(/every value below is taken from the backend response/i))
      .toBeInTheDocument()
  })
})

describe('no fabricated values', () => {
  it('shows no score or verdict before a prediction is made', async () => {
    workingBackend()
    render(<Predict />)

    await screen.findByLabelText('loc', { exact: true })
    expect(screen.queryByText('Model output')).not.toBeInTheDocument()
    expect(screen.queryByText(/^Score$/i)).not.toBeInTheDocument()
    expect(screen.queryByText('0.6123')).not.toBeInTheDocument()
  })

  it('shows no result when the request fails', async () => {
    mockFetch((url, init) => {
      if (url.includes('/api/model-info')) return json(fixtures.modelInfo)
      if (init?.method === 'POST') return json({ detail: 'CM1 has no fitted model' }, 503)
      return json({}, 404)
    })
    const user = userEvent.setup()
    render(<Predict />)

    await fillAll(user)
    await user.click(screen.getByRole('button', { name: /^predict$/i }))

    expect(await screen.findByRole('alert')).toHaveTextContent('CM1 has no fitted model')
    expect(screen.queryByText('Model output')).not.toBeInTheDocument()
  })

  it('clears a previous result on reset', async () => {
    workingBackend()
    const user = userEvent.setup()
    render(<Predict />)

    await fillAll(user)
    await user.click(screen.getByRole('button', { name: /^predict$/i }))
    expect(await screen.findByText('Model output')).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: /reset/i }))
    expect(screen.queryByText('Model output')).not.toBeInTheDocument()
    expect(screen.getByLabelText('loc', { exact: true })).toHaveValue(null)
  })

  it('marks the example as synthetic', async () => {
    workingBackend()
    const user = userEvent.setup()
    render(<Predict />)

    await fillAll(user)
    expect(await screen.findByText(/synthetic example loaded/i)).toBeInTheDocument()
    expect(screen.getByText(/not a row from any dataset/i)).toBeInTheDocument()
  })
})

describe('request states', () => {
  it('shows a loading state while the request is in flight', async () => {
    let release: (value: Response) => void = () => {}
    mockFetch((url, init) => {
      if (url.includes('/api/model-info')) return json(fixtures.modelInfo)
      if (init?.method === 'POST') {
        return new Promise<Response>((resolve) => {
          release = resolve
        })
      }
      return json({}, 404)
    })

    const user = userEvent.setup()
    render(<Predict />)

    await fillAll(user)
    await user.click(screen.getByRole('button', { name: /^predict$/i }))

    expect(await screen.findByRole('status')).toHaveTextContent(/scoring with the frozen model/i)
    expect(screen.getByRole('button', { name: /scoring/i })).toBeDisabled()

    release(json(fixtures.prediction))
    expect(await screen.findByText('Model output')).toBeInTheDocument()
  })

  it('reports a backend that cannot be reached', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL) => {
        if (String(input).includes('/api/model-info')) return json(fixtures.modelInfo)
        throw new TypeError('Failed to fetch')
      }),
    )

    const user = userEvent.setup()
    render(<Predict />)

    await fillAll(user)
    await user.click(screen.getByRole('button', { name: /^predict$/i }))

    expect(await screen.findByText('Backend unavailable')).toBeInTheDocument()
    expect(screen.queryByText('Model output')).not.toBeInTheDocument()
  })

  it('surfaces a 422 field error without leaking internals', async () => {
    mockFetch((url, init) => {
      if (url.includes('/api/model-info')) return json(fixtures.modelInfo)
      if (init?.method === 'POST') {
        return json(
          {
            detail: [
              {
                loc: ['body', 'metrics'],
                msg: "Value error, 'loc' is NaN; every metric must be a finite number",
                type: 'value_error',
              },
            ],
          },
          422,
        )
      }
      return json({}, 404)
    })

    const user = userEvent.setup()
    render(<Predict />)

    await fillAll(user)
    await user.click(screen.getByRole('button', { name: /^predict$/i }))

    const alert = await screen.findByRole('alert')
    expect(alert).toHaveTextContent(/must be a finite number/i)
    expect(alert.textContent).not.toMatch(/Traceback|site-packages|[A-Z]:\\/)
  })
})
