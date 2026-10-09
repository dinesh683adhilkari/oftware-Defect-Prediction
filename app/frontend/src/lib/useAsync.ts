import { useCallback, useEffect, useState } from 'react'

export interface AsyncState<T> {
  data: T | null
  error: unknown
  loading: boolean
  reload: () => void
}

/**
 * Run a fetch on mount and expose loading/error/data plus a retry.
 *
 * `deps` controls re-fetching. A result that arrives after the component has
 * unmounted, or after a newer request was issued, is discarded rather than
 * written into state.
 */
export function useAsync<T>(fetcher: () => Promise<T>, deps: unknown[] = []): AsyncState<T> {
  const [data, setData] = useState<T | null>(null)
  const [error, setError] = useState<unknown>(null)
  const [loading, setLoading] = useState(true)
  const [nonce, setNonce] = useState(0)

  const reload = useCallback(() => setNonce((value) => value + 1), [])

  useEffect(() => {
    let live = true
    setLoading(true)
    setError(null)

    fetcher()
      .then((result) => {
        if (!live) return
        setData(result)
        setError(null)
      })
      .catch((cause) => {
        if (!live) return
        setData(null)
        setError(cause)
      })
      .finally(() => {
        if (live) setLoading(false)
      })

    return () => {
      live = false
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, nonce])

  return { data, error, loading, reload }
}
