import * as React from 'react'
import { cva, type VariantProps } from 'class-variance-authority'
import { cn } from '@/lib/utils'

const badgeVariants = cva(
  'inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-xs font-semibold',
  {
    variants: {
      variant: {
        fake: 'bg-[var(--danger-bg)] text-[var(--danger-text)] border border-[var(--danger-border)]',
        real: 'bg-[var(--success-bg)] text-[var(--success-text)] border border-[var(--success-border)]',
        success: 'bg-[var(--success-bg)] text-[var(--success-text)] border border-[var(--success-border)]',
        warning: 'bg-[var(--warning-bg)] text-[var(--warning-text)] border border-[var(--warning-border)]',
        danger: 'bg-[var(--danger-bg)] text-[var(--danger-text)] border border-[var(--danger-border)]',
        brand: 'bg-[var(--brand-soft)] text-[var(--brand)] border border-[color-mix(in_srgb,var(--brand)_35%,transparent)]',
        neutral: 'bg-[var(--surface-2)] text-[var(--text-muted)] border border-[var(--border)]',
        outline: 'border border-[var(--border-strong)] text-[var(--text-muted)]',
      },
    },
    defaultVariants: { variant: 'neutral' },
  },
)

export interface BadgeProps extends React.HTMLAttributes<HTMLSpanElement>, VariantProps<typeof badgeVariants> {}

export function Badge({ className, variant, ...props }: BadgeProps) {
  return <span className={cn(badgeVariants({ variant }), className)} {...props} />
}
