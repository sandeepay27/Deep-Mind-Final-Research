import * as React from 'react'
import { cn } from '@/lib/utils'

export function Input({ className, ...props }: React.InputHTMLAttributes<HTMLInputElement>) {
  return (
    <input
      className={cn(
        'h-10 w-full rounded-[var(--radius-control)] border bg-[var(--surface)] px-3 text-sm outline-none transition-colors',
        'placeholder:text-[var(--text-subtle)] focus:border-[var(--brand)] focus:ring-2 focus:ring-[var(--brand-soft)]',
        className,
      )}
      style={{ borderColor: 'var(--border-strong)' }}
      {...props}
    />
  )
}

export function Textarea({ className, ...props }: React.TextareaHTMLAttributes<HTMLTextAreaElement>) {
  return (
    <textarea
      className={cn(
        'w-full rounded-[var(--radius-control)] border bg-[var(--surface)] px-3 py-2 text-sm outline-none transition-colors',
        'placeholder:text-[var(--text-subtle)] focus:border-[var(--brand)] focus:ring-2 focus:ring-[var(--brand-soft)]',
        className,
      )}
      style={{ borderColor: 'var(--border-strong)' }}
      {...props}
    />
  )
}

export function Select({ className, ...props }: React.SelectHTMLAttributes<HTMLSelectElement>) {
  return (
    <select
      className={cn(
        'h-10 w-full rounded-[var(--radius-control)] border bg-[var(--surface)] px-3 text-sm outline-none transition-colors',
        'focus:border-[var(--brand)] focus:ring-2 focus:ring-[var(--brand-soft)]',
        className,
      )}
      style={{ borderColor: 'var(--border-strong)' }}
      {...props}
    />
  )
}

export function Label({ className, ...props }: React.LabelHTMLAttributes<HTMLLabelElement>) {
  return <label className={cn('mb-1.5 block text-xs font-medium text-[var(--text-muted)]', className)} {...props} />
}
