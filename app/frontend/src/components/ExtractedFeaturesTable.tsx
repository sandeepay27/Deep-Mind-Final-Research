import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/Card'
import type { FeatureMap } from '@/api/types'
import { prettyLabel } from '@/lib/utils'

function formatValue(v: unknown): string {
  if (v === true || v === 1) return 'Yes'
  if (v === false || v === 0) return 'No'
  if (typeof v === 'number') return Number.isInteger(v) ? String(v) : v.toFixed(2)
  return String(v)
}

export function ExtractedFeaturesTable({ features }: { features: FeatureMap }) {
  const entries = Object.entries(features).filter(([, v]) => v !== null && v !== undefined && v !== '')
  if (entries.length === 0) return null

  return (
    <Card>
      <CardHeader>
        <CardTitle>Extracted features</CardTitle>
      </CardHeader>
      <CardContent>
        <div className="grid grid-cols-1 gap-x-6 gap-y-0 text-sm sm:grid-cols-2 lg:grid-cols-3">
          {entries.map(([k, v]) => (
            <div key={k} className="flex items-center justify-between gap-3 border-b py-1.5" style={{ borderColor: 'var(--border)' }}>
              <span className="truncate text-[var(--text-muted)]">{prettyLabel(k)}</span>
              <span className="shrink-0 font-medium">{formatValue(v)}</span>
            </div>
          ))}
        </div>
      </CardContent>
    </Card>
  )
}
