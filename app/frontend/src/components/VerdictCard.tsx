import { Card, CardContent } from '@/components/ui/Card'
import { Gauge } from '@/components/Gauge'
import { VerdictBadge } from '@/components/VerdictBadge'
import type { Confidence, Verdict } from '@/api/types'

export function VerdictCard({ probability, verdict, confidence, note }: {
  probability: number
  verdict: Verdict
  confidence: Confidence
  note?: string
}) {
  const high = confidence === 'HIGH'
  return (
    <Card className="overflow-hidden">
      <div
        style={{
          background: verdict === 'FAKE'
            ? 'radial-gradient(600px 200px at 20% -20%, var(--danger-bg), transparent 70%)'
            : 'radial-gradient(600px 200px at 20% -20%, var(--success-bg), transparent 70%)',
        }}
      >
        <CardContent className="flex flex-col items-center gap-6 py-8 sm:flex-row sm:justify-around">
          <Gauge probability={probability} verdict={verdict} size={184} />
          <div className="flex flex-col items-center gap-3 sm:items-start">
            <span className="text-xs font-semibold uppercase tracking-wide text-[var(--text-muted)]">Final verdict</span>
            <VerdictBadge verdict={verdict} size="lg" />
            <span
              className="inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-semibold"
              style={
                high
                  ? { background: 'var(--surface-2)', color: 'var(--text)', borderColor: 'var(--border-strong)' }
                  : { background: 'var(--warning-bg)', color: 'var(--warning-text)', borderColor: 'var(--warning-border)' }
              }
            >
              {high ? 'High confidence' : 'Medium confidence'}
            </span>
            {note && <p className="max-w-xs text-center text-xs text-[var(--text-muted)] sm:text-left">{note}</p>}
          </div>
        </CardContent>
      </div>
    </Card>
  )
}
