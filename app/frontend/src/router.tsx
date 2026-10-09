import { Suspense, lazy } from 'react'
import { createBrowserRouter } from 'react-router-dom'
import { Layout } from './components/Layout'
import { Spinner } from './components/ui'
import { Dashboard } from './pages/Dashboard'
import { Methodology } from './pages/Methodology'
import { Predict } from './pages/Predict'

// The two chart pages pull in Recharts, which is the bulk of the bundle.
// Loading them on demand keeps it out of the prediction path, which is the
// page people actually use.
const Performance = lazy(() =>
  import('./pages/Performance').then((module) => ({ default: module.Performance })),
)
const Explainability = lazy(() =>
  import('./pages/Explainability').then((module) => ({ default: module.Explainability })),
)

function Deferred({ children }: { children: React.ReactNode }) {
  return <Suspense fallback={<Spinner label="Loading page" />}>{children}</Suspense>
}

export const routes = [
  {
    path: '/',
    element: <Layout />,
    children: [
      { index: true, element: <Dashboard /> },
      { path: 'predict', element: <Predict /> },
      {
        path: 'performance',
        element: (
          <Deferred>
            <Performance />
          </Deferred>
        ),
      },
      {
        path: 'explainability',
        element: (
          <Deferred>
            <Explainability />
          </Deferred>
        ),
      },
      { path: 'methodology', element: <Methodology /> },
    ],
  },
]

export const router = createBrowserRouter(routes)
