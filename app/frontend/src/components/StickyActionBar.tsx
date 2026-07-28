import type { ReactNode } from 'react'
import { Loader2 } from 'lucide-react'
import { Button } from '@/components/ui/Button'

// A bar pinned to the bottom of the viewport (while its container is on screen)
// holding a short live summary and the primary action, so it never scrolls away.
export function StickyActionBar({
  summary,
  actionLabel,
  onAction,
  disabled,
  loading,
  loadingLabel,
  icon,
}: {
  summary: ReactNode
  actionLabel: string
  onAction: () => void
  disabled?: boolean
  loading?: boolean
  loadingLabel?: string
  icon?: ReactNode
}) {
  return (
    <div className="sticky bottom-4 z-30 mt-4">
      <div
        className="flex items-center justify-between gap-4 rounded-[var(--radius-card)] border px-4 py-3 shadow-[var(--shadow-hover)] backdrop-blur"
        style={{ background: 'color-mix(in srgb, var(--surface) 90%, transparent)', borderColor: 'var(--border-strong)' }}
      >
        <div className="min-w-0 text-xs text-[var(--text-muted)] sm:text-sm">{summary}</div>
        <Button size="lg" onClick={onAction} disabled={disabled || loading} className="shrink-0">
          {loading ? (
            <>
              <Loader2 size={18} className="animate-spin" /> {loadingLabel ?? 'Working…'}
            </>
          ) : (
            <>
              {icon} {actionLabel}
            </>
          )}
        </Button>
      </div>
    </div>
  )
}
