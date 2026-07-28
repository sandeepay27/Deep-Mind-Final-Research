import { BarChart, Bar, XAxis, YAxis, ResponsiveContainer, Tooltip, Cell } from 'recharts'
import { RotateCcw } from 'lucide-react'
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from '@/components/ui/Card'
import { Button } from '@/components/ui/Button'
import { DEFAULT_WEIGHTS, MODULE_LABELS, type ModuleName, type ModuleResult, type Weights } from '@/api/types'

const ORDER: ModuleName[] = ['metadata', 'text', 'layout', 'behaviour']

export function WeightSliders({ weights, onChange, modules }: {
  weights: Weights
  onChange: (w: Weights) => void
  modules?: Record<ModuleName, ModuleResult>
}) {
  const sum = ORDER.reduce((s, m) => s + weights[m], 0)

  // Contribution of each available module to the final weighted score.
  const contribData = modules
    ? (() => {
        const available = ORDER.filter((m) => modules[m]?.available && modules[m]?.probability !== null)
        const wSum = available.reduce((s, m) => s + (weights[m] ?? 0), 0) || 1
        return available.map((m) => ({
          module: MODULE_LABELS[m],
          contribution: Math.round(((weights[m] ?? 0) / wSum) * (modules[m].probability ?? 0) * 100),
          fake: (modules[m].probability ?? 0) >= 0.5,
        }))
      })()
    : []

  return (
    <Card>
      <CardHeader className="flex-row items-center justify-between">
        <div>
          <CardTitle>Fusion weights</CardTitle>
          <CardDescription>Drag to reweight modules; the score renormalises live.</CardDescription>
        </div>
        <Button variant="outline" size="sm" onClick={() => onChange({ ...DEFAULT_WEIGHTS })}>
          <RotateCcw size={13} /> Reset
        </Button>
      </CardHeader>
      <CardContent className="space-y-4">
        {ORDER.map((m) => (
          <div key={m}>
            <div className="mb-1 flex items-center justify-between text-xs">
              <span className="font-medium">{MODULE_LABELS[m]}</span>
              <span className="rounded-md px-1.5 py-0.5 font-mono text-[var(--text-muted)]" style={{ background: 'var(--surface-2)' }}>
                {weights[m].toFixed(2)}
              </span>
            </div>
            <input
              type="range"
              min={0}
              max={1}
              step={0.01}
              value={weights[m]}
              onChange={(e) => onChange({ ...weights, [m]: Number(e.target.value) })}
              className="w-full accent-cyan-600"
              aria-label={`${MODULE_LABELS[m]} weight`}
            />
          </div>
        ))}
        <p className="text-[11px] text-[var(--text-muted)]">
          Sum {sum.toFixed(2)}{sum !== 1 ? ' (renormalised to 1 across available modules)' : ''}
        </p>

        {contribData.length > 0 && (
          <div>
            <p className="mb-1 text-[11px] font-semibold uppercase tracking-wide text-[var(--text-subtle)]">
              Contribution to final score
            </p>
            <div className="h-40 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={contribData} layout="vertical" margin={{ left: 8, right: 24, top: 4, bottom: 4 }}>
                  <XAxis type="number" domain={[0, 100]} tick={{ fill: 'var(--text-muted)', fontSize: 10 }} unit="%" />
                  <YAxis type="category" dataKey="module" width={96} tick={{ fill: 'var(--text-muted)', fontSize: 11 }} />
                  <Tooltip
                    cursor={{ fill: 'var(--surface-2)' }}
                    contentStyle={{ background: 'var(--overlay)', border: '1px solid var(--border)', borderRadius: 10, fontSize: 12 }}
                    formatter={(value) => [`${value}%`, 'Contribution']}
                  />
                  <Bar dataKey="contribution" radius={[0, 6, 6, 0]} barSize={16}>
                    {contribData.map((d, i) => (
                      <Cell key={i} fill={d.fake ? '#c0392b' : '#16a34a'} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        )}
      </CardContent>
    </Card>
  )
}
