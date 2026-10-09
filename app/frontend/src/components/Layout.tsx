import {
  BarChart3,
  BookOpen,
  LayoutDashboard,
  Lightbulb,
  Moon,
  ScatterChart,
  Sun,
} from 'lucide-react'
import { NavLink, Outlet } from 'react-router-dom'
import { useEffect, useState } from 'react'

const NAV = [
  { to: '/', label: 'Dashboard', icon: LayoutDashboard },
  { to: '/predict', label: 'Defect Prediction', icon: ScatterChart },
  { to: '/performance', label: 'Model Performance', icon: BarChart3 },
  { to: '/explainability', label: 'Explainability', icon: Lightbulb },
  { to: '/methodology', label: 'Methodology', icon: BookOpen },
]

type Theme = 'light' | 'dark' | 'system'

function useTheme() {
  const [theme, setTheme] = useState<Theme>(() => {
    try {
      const stored = localStorage.getItem('sdp-theme')
      if (stored === 'light' || stored === 'dark') return stored
    } catch {
      // Private browsing or blocked storage: fall through to the OS setting.
    }
    return 'system'
  })

  useEffect(() => {
    const root = document.documentElement
    if (theme === 'system') root.removeAttribute('data-theme')
    else root.setAttribute('data-theme', theme)
    try {
      if (theme === 'system') localStorage.removeItem('sdp-theme')
      else localStorage.setItem('sdp-theme', theme)
    } catch {
      // Remembering the choice is a convenience, never a requirement.
    }
  }, [theme])

  return { theme, setTheme }
}

export function Layout() {
  const { theme, setTheme } = useTheme()
  const dark =
    theme === 'dark' ||
    (theme === 'system' &&
      typeof window !== 'undefined' &&
      window.matchMedia?.('(prefers-color-scheme: dark)').matches)

  return (
    <div className="min-h-screen bg-plane lg:flex">
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:absolute focus:z-50 focus:m-3 focus:rounded-lg focus:bg-surface focus:p-2"
      >
        Skip to content
      </a>

      <aside
        className="shrink-0 border-b bg-surface lg:h-screen lg:w-64 lg:sticky lg:top-0 lg:border-r lg:border-b-0"
        style={{ borderColor: 'var(--hairline)' }}
      >
        <div className="flex items-center justify-between p-5 lg:block">
          <div>
            <p className="text-sm font-semibold text-ink">Defect Prediction</p>
            <p className="mt-0.5 text-xs text-ink-muted">
              NASA/PROMISE · frozen Phase 11 models
            </p>
          </div>
          <button
            type="button"
            onClick={() => setTheme(dark ? 'light' : 'dark')}
            aria-label={dark ? 'Switch to light theme' : 'Switch to dark theme'}
            className="rounded-lg border p-2 text-ink-secondary hover:text-ink lg:mt-4"
            style={{ borderColor: 'var(--hairline)' }}
          >
            {dark ? <Sun className="h-4 w-4" aria-hidden="true" /> : <Moon className="h-4 w-4" aria-hidden="true" />}
          </button>
        </div>

        <nav aria-label="Primary" className="px-3 pb-4">
          <ul className="flex flex-wrap gap-1 lg:flex-col">
            {NAV.map(({ to, label, icon: Icon }) => (
              <li key={to}>
                <NavLink
                  to={to}
                  end={to === '/'}
                  className={({ isActive }) =>
                    `flex items-center gap-2.5 rounded-lg px-3 py-2 text-sm font-medium transition-colors ${
                      isActive ? 'text-ink' : 'text-ink-secondary hover:text-ink'
                    }`
                  }
                  style={({ isActive }) =>
                    isActive ? { background: 'var(--accent-wash)' } : undefined
                  }
                >
                  <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
                  {label}
                </NavLink>
              </li>
            ))}
          </ul>
        </nav>
      </aside>

      <main id="main" className="min-w-0 flex-1 px-4 py-8 sm:px-8">
        <div className="mx-auto max-w-6xl">
          <Outlet />
        </div>
      </main>
    </div>
  )
}
