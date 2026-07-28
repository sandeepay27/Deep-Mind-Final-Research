import { Radar, RadarChart, PolarGrid, PolarAngleAxis, PolarRadiusAxis, ResponsiveContainer, Tooltip } from 'recharts'
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from '@/components/ui/Card'
import { MODULE_LABELS, type ModuleName, type ModuleResult } from '@/api/types'

export function ScoreRadar({ modules }: { modules: Record<ModuleName, ModuleResult> }) {
  const data = (Object.keys(MODULE_LABELS) as ModuleName[]).map((m) => ({
    module: MODULE_LABELS[m],
    probability: Math.round((modules[m]?.probability ?? 0) * 100),
  }))

  return (
    <Card>
      <CardHeader>
        <CardTitle>Module probabilities</CardTitle>
        <CardDescription>Fake probability from each of the four checks.</CardDescription>
      </CardHeader>
      <CardContent>
        <div className="h-72 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <RadarChart data={data} outerRadius="72%">
              <defs>
                <linearGradient id="radar-fill" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor="#2fbfd3" stopOpacity={0.5} />
                  <stop offset="100%" stopColor="#17a2b8" stopOpacity={0.15} />
                </linearGradient>
              </defs>
              <PolarGrid stroke="var(--border)" />
              <PolarAngleAxis dataKey="module" tick={{ fill: 'var(--text-muted)', fontSize: 11 }} />
              <PolarRadiusAxis angle={90} domain={[0, 100]} tick={{ fill: 'var(--text-subtle)', fontSize: 10 }} />
              <Radar name="Fake probability" dataKey="probability" stroke="#17a2b8" strokeWidth={2} fill="url(#radar-fill)" />
              <Tooltip
                contentStyle={{ background: 'var(--overlay)', border: '1px solid var(--border)', borderRadius: 10, fontSize: 12 }}
                formatter={(value) => [`${value}%`, 'Fake probability']}
              />
            </RadarChart>
          </ResponsiveContainer>
        </div>
      </CardContent>
    </Card>
  )
}
