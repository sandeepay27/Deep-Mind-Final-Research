import { Card, CardContent } from '@/components/ui/Card'
import { VerdictBadge } from '@/components/VerdictBadge'
import { Gauge } from '@/components/Gauge'
import { MODULE_LABELS, type ModuleName, type ModuleResult } from '@/api/types'
import { prettyLabel } from '@/lib/utils'

function ModuleCard({ name, result }: { name: ModuleName; result: ModuleResult }) {
  return (
    <Card hover className={!result.available ? 'opacity-80' : undefined}>
      <CardContent className="flex gap-4">
        <div className="shrink-0">
          <Gauge probability={result.probability ?? 0.5} verdict={result.verdict} size={92} label="fake" />
        </div>
        <div className="min-w-0 flex-1">
          <div className="flex items-center justify-between gap-2">
            <h3 className="truncate text-sm font-semibold">{MODULE_LABELS[name]}</h3>
            <VerdictBadge verdict={result.verdict} size="sm" />
          </div>
          <p className="mt-0.5 text-xs text-[var(--text-muted)]">
            {result.available ? `${result.confidence === 'HIGH' ? 'High' : 'Medium'} confidence` : 'Not available'}
          </p>

          {!result.available ? (
            <p className="mt-2 text-xs text-[var(--warning-text)]">
              {result.note ?? 'Not enough information was available for a confident result.'}
            </p>
          ) : (
            <div className="mt-2">
              <p className="mb-1 text-[10px] font-semibold uppercase tracking-wide text-[var(--text-subtle)]">
                Key indicators
              </p>
              <div className="flex flex-wrap gap-1.5">
                {result.top_features.length === 0 && (
                  <span className="text-xs text-[var(--text-muted)]">None reported</span>
                )}
                {result.top_features.map((f) => (
                  <span key={f} className="rounded-md px-2 py-0.5 text-[11px]"
                    style={{ background: 'var(--surface-2)' }}>
                    {prettyLabel(f)}
                  </span>
                ))}
              </div>
            </div>
          )}
        </div>
      </CardContent>
    </Card>
  )
}

export function ModuleBreakdown({ modules }: { modules: Record<ModuleName, ModuleResult> }) {
  const order: ModuleName[] = ['metadata', 'text', 'layout', 'behaviour']
  return (
    <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
      {order.map((m) => (
        <ModuleCard key={m} name={m} result={modules[m]} />
      ))}
    </div>
  )
}
