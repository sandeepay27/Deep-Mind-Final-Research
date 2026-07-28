import type { ReactNode } from 'react'
import { useCountUp } from '@/lib/useCountUp'
import { cn } from '@/lib/utils'

// A compact stat tile with an animated count up number and a small bar meter.
export function StatCard({
  label,
  value,
  suffix = '',
  decimals = 0,
  icon,
  meter,
  tone = 'brand',
  className,
}: {
  label: string
  value: number
  suffix?: string
  decimals?: number
  icon?: ReactNode
  /** 0 to 1 fraction to fill the meter; omit to hide the meter */
  meter?: number
  tone?: 'brand' | 'success' | 'warning' | 'danger'
  className?: string
}) {
  const shown = useCountUp(value)
  const toneVar =
    tone === 'success' ? 'var(--success)' : tone === 'warning' ? 'var(--warning)' : tone === 'danger' ? 'var(--danger)' : 'var(--brand)'

  return (
    <div
      className={cn(
        'rounded-[var(--radius-card)] border bg-[var(--surface)] p-4 shadow-[var(--shadow-card)]',
        className,
      )}
      style={{ borderColor: 'var(--border)' }}
    >
      <div className="flex items-center justify-between">
        <span className="text-xs font-medium text-[var(--text-muted)]">{label}</span>
        {icon && <span style={{ color: toneVar }}>{icon}</span>}
      </div>
      <div className="mt-1.5 text-2xl font-extrabold tracking-tight">
        {shown.toFixed(decimals)}
        <span className="text-base font-bold text-[var(--text-muted)]">{suffix}</span>
      </div>
      {meter !== undefined && (
        <div className="mt-2.5 h-1.5 overflow-hidden rounded-full bg-[var(--surface-2)]">
          <div
            className="h-full rounded-full transition-[width] duration-700"
            style={{ width: `${Math.min(100, Math.max(0, meter * 100))}%`, background: toneVar }}
          />
        </div>
      )}
    </div>
  )
}
