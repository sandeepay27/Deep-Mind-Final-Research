import type { Mode, Platform } from '@/api/types'
import { Input } from '@/components/ui/Input'
import { Button } from '@/components/ui/Button'
import { PlatformIcon, PLATFORM_LABELS } from '@/components/PlatformIcon'
import { cn } from '@/lib/utils'
import { Sparkles, Globe2, Search } from 'lucide-react'

const PLATFORMS: Platform[] = ['instagram', 'facebook', 'x']

export function InputChooser({
  mode, onModeChange, platform, onPlatformChange, target, onTargetChange,
  onFetchLive, fetching,
}: {
  mode: Mode
  onModeChange: (m: Mode) => void
  platform: Platform
  onPlatformChange: (p: Platform) => void
  target: string
  onTargetChange: (t: string) => void
  onFetchLive: () => void
  fetching?: boolean
}) {
  return (
    <div className="rounded-[var(--radius-card)] border p-4 shadow-[var(--shadow-card)] sm:p-5"
      style={{ borderColor: 'var(--border)', background: 'var(--surface)' }}>
      {/* mode segmented control */}
      <div className="mb-4 grid grid-cols-2 gap-2 rounded-[var(--radius-control)] p-1"
        style={{ background: 'var(--surface-2)' }}>
        {([
          { m: 'manual' as Mode, label: 'Use Test Data', icon: Sparkles },
          { m: 'live' as Mode, label: 'Fetch Live Profile', icon: Globe2 },
        ]).map(({ m, label, icon: Icon }) => (
          <button
            key={m}
            onClick={() => onModeChange(m)}
            aria-pressed={mode === m}
            className={cn(
              'flex items-center justify-center gap-2 rounded-[calc(var(--radius-control)-0.2rem)] px-4 py-2.5 text-sm font-semibold transition-all',
              mode === m
                ? 'bg-[var(--surface)] text-[var(--brand)] shadow-sm'
                : 'text-[var(--text-muted)] hover:text-[var(--text)]',
            )}
          >
            <Icon size={16} /> {label}
          </button>
        ))}
      </div>

      {/* platform picker */}
      <div>
        <span className="mb-1.5 block text-xs font-medium text-[var(--text-muted)]">Platform</span>
        <div className="flex flex-wrap gap-2">
          {PLATFORMS.map((p) => (
            <button
              key={p}
              onClick={() => onPlatformChange(p)}
              aria-pressed={platform === p}
              className={cn(
                'inline-flex items-center gap-2 rounded-[var(--radius-control)] border px-3.5 py-2 text-sm font-medium transition-colors',
                platform === p
                  ? 'border-[var(--brand)] bg-[var(--brand-soft)] text-[var(--brand)]'
                  : 'text-[var(--text-muted)] hover:bg-[var(--surface-2)]',
              )}
              style={{ borderColor: platform === p ? undefined : 'var(--border-strong)' }}
            >
              <PlatformIcon platform={p} size={16} /> {PLATFORM_LABELS[p]}
            </button>
          ))}
        </div>
      </div>

      {mode === 'live' && (
        <div className="mt-4">
          <span className="mb-1.5 block text-xs font-medium text-[var(--text-muted)]">Profile username or URL</span>
          <div className="flex gap-2">
            <Input
              placeholder="e.g. nasa or a full profile link"
              value={target}
              onChange={(e) => onTargetChange(e.target.value)}
              onKeyDown={(e) => { if (e.key === 'Enter' && target && !fetching) onFetchLive() }}
            />
            <Button onClick={onFetchLive} disabled={!target || fetching} className="shrink-0">
              <Search size={16} /> {fetching ? 'Fetching…' : 'Fetch'}
            </Button>
          </div>
          <p className="mt-3 text-[11px] leading-snug text-[var(--text-subtle)]">
            For research and demonstration on public profiles only. Automated collection may
            violate a platform's Terms of Service, so results can sometimes be partial or blocked.
            If that happens you can fall back to manual entry.
          </p>
        </div>
      )}
    </div>
  )
}
