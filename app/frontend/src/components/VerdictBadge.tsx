import { ShieldCheck, ShieldAlert, ShieldQuestion } from 'lucide-react'
import type { Verdict } from '@/api/types'
import { cn } from '@/lib/utils'

// Maps the API verdict to friendly on-screen wording (no symbols).
export function verdictWord(verdict: Verdict | null): string {
  if (verdict === 'FAKE') return 'Fake'
  if (verdict === 'REAL') return 'Genuine'
  return 'Unknown'
}

export function VerdictBadge({ verdict, size = 'md', className }: {
  verdict: Verdict | null
  size?: 'sm' | 'md' | 'lg'
  className?: string
}) {
  const Icon = verdict === 'FAKE' ? ShieldAlert : verdict === 'REAL' ? ShieldCheck : ShieldQuestion
  const tone =
    verdict === 'FAKE'
      ? 'bg-[var(--danger-bg)] text-[var(--danger-text)] border-[var(--danger-border)]'
      : verdict === 'REAL'
        ? 'bg-[var(--success-bg)] text-[var(--success-text)] border-[var(--success-border)]'
        : 'bg-[var(--surface-2)] text-[var(--text-muted)] border-[var(--border)]'

  const sizing =
    size === 'lg'
      ? 'gap-2 px-4 py-1.5 text-lg'
      : size === 'sm'
        ? 'gap-1 px-2.5 py-0.5 text-xs'
        : 'gap-1.5 px-3 py-1 text-sm'

  const iconSize = size === 'lg' ? 22 : size === 'sm' ? 13 : 16

  return (
    <span className={cn('inline-flex items-center rounded-full border font-bold', tone, sizing, className)}>
      <Icon size={iconSize} />
      {verdictWord(verdict)}
    </span>
  )
}
