import { useQuery } from '@tanstack/react-query'
import { Check } from 'lucide-react'
import { getSamples } from '@/api/endpoints'
import type { Platform, SampleProfile } from '@/api/types'
import { PlatformIcon } from '@/components/PlatformIcon'
import { Skeleton } from '@/components/ui/Skeleton'
import { cn } from '@/lib/utils'

// Strips the trailing "(real)"/"(fake)" and the leading platform prefix from a
// sample label so the card can show a clean display name.
function displayName(label: string): string {
  const afterColon = label.includes(':') ? label.slice(label.indexOf(':') + 1) : label
  return afterColon.replace(/\((real|fake)\)/i, '').trim()
}

export function SampleProfileGrid({ platform, selectedId, onSelect }: {
  platform: Platform
  selectedId: string | null
  onSelect: (s: SampleProfile) => void
}) {
  const { data, isLoading, isError } = useQuery({ queryKey: ['samples'], queryFn: getSamples })
  const samples = data?.filter((s) => s.platform === platform) ?? []

  if (isLoading) {
    return (
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
        {[0, 1, 2].map((i) => <Skeleton key={i} className="h-24" />)}
      </div>
    )
  }

  if (isError) {
    return <p className="text-sm text-[var(--text-muted)]">Sample profiles could not be loaded.</p>
  }

  if (samples.length === 0) {
    return <p className="text-sm text-[var(--text-muted)]">No sample profiles for this platform yet.</p>
  }

  return (
    <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
      {samples.map((s) => {
        const selected = s.id === selectedId
        const fake = s.is_fake_label === 'fake'
        return (
          <button
            key={s.id}
            type="button"
            onClick={() => onSelect(s)}
            aria-pressed={selected}
            className={cn(
              'relative flex items-start gap-3 rounded-[var(--radius-card)] border p-4 text-left transition-all duration-200',
              'hover:-translate-y-0.5 hover:shadow-[var(--shadow-hover)]',
              selected ? 'ring-2 ring-[var(--brand)]' : '',
            )}
            style={{
              borderColor: selected ? 'var(--brand)' : 'var(--border)',
              background: 'var(--surface)',
            }}
          >
            <span
              className="flex h-11 w-11 shrink-0 items-center justify-center rounded-full"
              style={{ background: 'var(--brand-soft)', color: 'var(--brand)' }}
            >
              <PlatformIcon platform={s.platform} size={22} />
            </span>
            <span className="min-w-0 flex-1">
              <span className="block truncate text-sm font-semibold">{displayName(s.label)}</span>
              <span
                className="mt-1 inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] font-semibold"
                style={
                  fake
                    ? { background: 'var(--danger-bg)', color: 'var(--danger-text)', borderColor: 'var(--danger-border)' }
                    : { background: 'var(--success-bg)', color: 'var(--success-text)', borderColor: 'var(--success-border)' }
                }
              >
                {fake ? 'Fake example' : 'Genuine example'}
              </span>
            </span>
            {selected && (
              <span className="absolute right-3 top-3 flex h-5 w-5 items-center justify-center rounded-full bg-cyan-600 text-white">
                <Check size={13} />
              </span>
            )}
          </button>
        )
      })}
    </div>
  )
}
