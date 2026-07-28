import { useState } from 'react'
import { Loader2, CircleCheck, CircleX } from 'lucide-react'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/Card'
import { Badge } from '@/components/ui/Badge'
import { ImageLightbox } from '@/components/ImageLightbox'
import type { StepInfo } from '@/api/types'
import { prettyLabel } from '@/lib/utils'

function statusVariant(status: string) {
  if (status === 'ok') return 'success' as const
  if (status === 'partial') return 'warning' as const
  return 'danger' as const
}

function statusLabel(status: string) {
  if (status === 'ok') return 'Complete'
  if (status === 'partial') return 'Partial'
  if (status === 'blocked') return 'Blocked'
  return prettyLabel(status)
}

export function ScreenshotTimeline({ steps, status, loading }: {
  steps: StepInfo[]
  status?: string | null
  loading?: boolean
}) {
  const [lightbox, setLightbox] = useState<string | null>(null)

  if (!loading && steps.length === 0) return null

  return (
    <Card>
      <CardHeader className="flex-row items-center justify-between">
        <CardTitle>Live collection steps</CardTitle>
        {status && <Badge variant={statusVariant(status)}>{statusLabel(status)}</Badge>}
      </CardHeader>
      <CardContent>
        {loading ? (
          <div className="flex items-center gap-2 py-2 text-sm text-[var(--text-muted)]">
            <Loader2 size={16} className="animate-spin text-[var(--brand)]" />
            Launching the browser and navigating to the profile…
          </div>
        ) : (
          <ol className="relative space-y-5">
            {/* vertical rail */}
            <span className="absolute left-[9px] top-1 bottom-1 w-px" style={{ background: 'var(--border)' }} aria-hidden />
            {steps.map((s, i) => (
              <li key={i} className="relative flex gap-4 pl-7">
                <span className="absolute left-0 top-0.5 z-10 flex h-[19px] w-[19px] items-center justify-center rounded-full"
                  style={{ background: 'var(--surface)' }}>
                  {s.ok
                    ? <CircleCheck size={19} className="text-[var(--success)]" />
                    : <CircleX size={19} className="text-[var(--danger)]" />}
                </span>
                <div className="min-w-0 flex-1">
                  <p className="text-sm font-medium">{prettyLabel(s.step)}</p>
                  {s.error && <p className="mt-0.5 text-xs text-[var(--danger-text)]">{s.error}</p>}
                  {s.screenshot && (
                    <button
                      onClick={() => setLightbox(s.screenshot)}
                      className="group mt-2 block overflow-hidden rounded-lg border transition-all hover:shadow-[var(--shadow-hover)]"
                      style={{ borderColor: 'var(--border)' }}
                      aria-label={`Open screenshot for ${prettyLabel(s.step)}`}
                    >
                      <img src={s.screenshot} alt={prettyLabel(s.step)}
                        className="h-32 w-full max-w-xs object-cover object-top transition-transform duration-300 group-hover:scale-[1.02]" loading="lazy" />
                    </button>
                  )}
                </div>
              </li>
            ))}
          </ol>
        )}
      </CardContent>
      {lightbox && <ImageLightbox src={lightbox} onClose={() => setLightbox(null)} />}
    </Card>
  )
}
