import { Link, useLocation, useNavigate, useParams } from 'react-router-dom'
import { BarChart, Bar, XAxis, YAxis, ResponsiveContainer, Tooltip, Cell } from 'recharts'
import { ArrowLeft } from 'lucide-react'
import type { ModuleName, ModuleResponse } from '@/api/types'
import { MODULE_LABELS } from '@/api/types'
import { Gauge } from '@/components/Gauge'
import { VerdictBadge } from '@/components/VerdictBadge'
import { ScreenshotTimeline } from '@/components/ScreenshotTimeline'
import { ExtractedFeaturesTable } from '@/components/ExtractedFeaturesTable'
import { WarningBanner } from '@/components/ErrorBanner'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/Card'
import { Button } from '@/components/ui/Button'
import { prettyLabel } from '@/lib/utils'

export interface ModuleResultState {
  result: ModuleResponse
}

export function ModuleResultPage() {
  const { name } = useParams<{ name: ModuleName }>()
  const location = useLocation()
  const navigate = useNavigate()
  const state = location.state as ModuleResultState | null
  const module = name as ModuleName

  if (!state || !module) {
    return (
      <div className="space-y-4">
        <h1 className="text-2xl font-bold">No module result yet</h1>
        <Card>
          <CardContent className="py-10 text-center text-sm text-[var(--text-muted)]">
            <p className="mb-4">Run a module first to see its result here.</p>
            <Button onClick={() => navigate(`/module/${module ?? 'metadata'}`)}>Go to module</Button>
          </CardContent>
        </Card>
      </div>
    )
  }

  const { result } = state
  const r = result.result
  const pct = Math.round((r.probability ?? 0.5) * 100)

  // No per-feature magnitudes are returned, so bars reflect the reported ranking.
  const featureData = r.top_features.map((f, i) => ({
    feature: prettyLabel(f),
    weight: Math.round(((r.top_features.length - i) / r.top_features.length) * 100),
  }))
  const barColor = r.verdict === 'FAKE' ? '#c0392b' : r.verdict === 'REAL' ? '#16a34a' : '#7b99c6'

  const explanation = !r.available
    ? (r.note ?? 'There was not enough information for a confident result from this check.')
    : `The ${MODULE_LABELS[module]} check estimates a ${pct}% chance this account is fake` +
      (r.top_features.length ? `, driven most by ${prettyLabel(r.top_features[0])}.` : '.')

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">{MODULE_LABELS[module]} result</h1>
          <p className="mt-1 text-sm text-[var(--text-muted)]">
            {r.available
              ? 'Enough information was available for a confident result'
              : 'Limited information available, so this result has lower confidence'}
          </p>
        </div>
        <Link to={`/module/${module}`} className="inline-flex items-center gap-1.5 text-sm font-medium text-[var(--brand)] hover:underline">
          <ArrowLeft size={16} /> New run
        </Link>
      </div>

      <WarningBanner messages={result.warnings} />

      {result.collector_status && (
        <ScreenshotTimeline steps={result.steps} status={result.collector_status} />
      )}

      <Card className="overflow-hidden">
        <CardContent className="flex flex-col items-center gap-6 py-8 sm:flex-row sm:justify-around">
          <Gauge probability={r.probability ?? 0.5} verdict={r.verdict} size={168} />
          <div className="flex flex-col items-center gap-3 sm:items-start">
            <span className="text-xs font-semibold uppercase tracking-wide text-[var(--text-muted)]">Module verdict</span>
            <VerdictBadge verdict={r.verdict} size="lg" />
            <span
              className="inline-flex items-center rounded-full border px-3 py-1 text-xs font-semibold"
              style={
                r.available && r.confidence === 'HIGH'
                  ? { background: 'var(--surface-2)', color: 'var(--text)', borderColor: 'var(--border-strong)' }
                  : { background: 'var(--warning-bg)', color: 'var(--warning-text)', borderColor: 'var(--warning-border)' }
              }
            >
              {!r.available ? 'Not available' : r.confidence === 'HIGH' ? 'High confidence' : 'Medium confidence'}
            </span>
            <p className="max-w-xs text-center text-sm text-[var(--text-muted)] sm:text-left">{explanation}</p>
          </div>
        </CardContent>
      </Card>

      {featureData.length > 0 && (
        <Card>
          <CardHeader>
            <CardTitle>Key indicators</CardTitle>
          </CardHeader>
          <CardContent>
            <div style={{ height: featureData.length * 42 + 16 }} className="w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={featureData} layout="vertical" margin={{ left: 8, right: 24, top: 4, bottom: 4 }}>
                  <XAxis type="number" domain={[0, 100]} hide />
                  <YAxis type="category" dataKey="feature" width={160} tick={{ fill: 'var(--text-muted)', fontSize: 12 }} />
                  <Tooltip
                    cursor={{ fill: 'var(--surface-2)' }}
                    contentStyle={{ background: 'var(--overlay)', border: '1px solid var(--border)', borderRadius: 10, fontSize: 12 }}
                    formatter={() => ['ranked signal', '']}
                  />
                  <Bar dataKey="weight" radius={[0, 6, 6, 0]} barSize={18}>
                    {featureData.map((_, i) => <Cell key={i} fill={barColor} />)}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
            <p className="mt-2 text-[11px] text-[var(--text-muted)]">
              Signals that most influenced this result, shown in order of importance.
            </p>
          </CardContent>
        </Card>
      )}

      {result.extracted_features && <ExtractedFeaturesTable features={result.extracted_features} />}
    </div>
  )
}
