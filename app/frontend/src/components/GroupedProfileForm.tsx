import { useState } from 'react'
import { AnimatePresence, motion } from 'motion/react'
import { ChevronDown, UserSquare2, MessageSquareText, LayoutGrid, Activity, ClipboardCheck } from 'lucide-react'
import type { FeatureMap, ModuleName } from '@/api/types'
import { FIELD_GROUPS, type FieldDef } from '@/lib/fieldDefs'
import { ProfileField } from '@/components/ProfileForm'
import { Textarea, Label } from '@/components/ui/Input'
import { cn } from '@/lib/utils'
import type { IconType } from '@/lib/nav'

const SECTION_META: Record<ModuleName, { title: string; icon: IconType }> = {
  metadata: { title: 'Account Stats', icon: UserSquare2 },
  text: { title: 'Text', icon: MessageSquareText },
  layout: { title: 'Layout', icon: LayoutGrid },
  behaviour: { title: 'Behaviour', icon: Activity },
}

function isSet(v: FeatureMap[string]) {
  return v !== undefined && v !== null && v !== ''
}

export function countSet(values: FeatureMap, defs: FieldDef[]) {
  return defs.filter((d) => isSet(values[d.key])).length
}

function Section({ open, onToggle, title, icon: Icon, badge, children }: {
  open: boolean
  onToggle: () => void
  title: string
  icon: IconType
  badge: string
  children: React.ReactNode
}) {
  return (
    <div className="overflow-hidden rounded-[var(--radius-control)] border" style={{ borderColor: 'var(--border)' }}>
      <button
        type="button"
        onClick={onToggle}
        aria-expanded={open}
        className={cn(
          'flex w-full items-center gap-3 px-4 py-3 text-left transition-colors',
          open ? 'bg-[var(--surface-2)]' : 'hover:bg-[var(--surface-2)]',
        )}
      >
        <span className="flex h-8 w-8 items-center justify-center rounded-lg"
          style={{ background: 'var(--brand-soft)', color: 'var(--brand)' }}>
          <Icon size={16} />
        </span>
        <span className="flex-1 text-sm font-semibold">{title}</span>
        <span className="text-[11px] font-medium text-[var(--text-muted)]">{badge}</span>
        <ChevronDown size={16} className={cn('text-[var(--text-muted)] transition-transform duration-200', open && 'rotate-180')} />
      </button>
      <AnimatePresence initial={false}>
        {open && (
          <motion.div
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: 'auto', opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.2, ease: 'easeInOut' }}
            className="overflow-hidden"
          >
            <div className="border-t p-4" style={{ borderColor: 'var(--border)' }}>{children}</div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}

export function GroupedProfileForm({
  modules,
  values,
  onChange,
  commentsText,
  onCommentsChange,
  showComments = false,
  showReview = true,
}: {
  modules: ModuleName[]
  values: FeatureMap
  onChange: (key: string, value: FeatureMap[string]) => void
  commentsText?: string
  onCommentsChange?: (v: string) => void
  showComments?: boolean
  showReview?: boolean
}) {
  const [openKey, setOpenKey] = useState<string>(modules[0] ?? '')
  const toggle = (key: string) => setOpenKey((k) => (k === key ? '' : key))

  const commentCount = commentsText ? commentsText.split('\n').map((c) => c.trim()).filter(Boolean).length : 0

  return (
    <div className="space-y-3">
      {modules.map((m) => {
        const defs = FIELD_GROUPS[m]
        const meta = SECTION_META[m]
        const set = countSet(values, defs)
        const withComments = showComments && m === 'behaviour'
        return (
          <Section
            key={m}
            open={openKey === m}
            onToggle={() => toggle(m)}
            title={meta.title}
            icon={meta.icon}
            badge={`${set} of ${defs.length} set`}
          >
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              {defs.map((def) => (
                <ProfileField key={def.key} def={def} value={values[def.key]} onChange={(v) => onChange(def.key, v)} />
              ))}
            </div>
            {withComments && (
              <div className="mt-4">
                <Label>Comments (optional, improves this check using comment analysis)</Label>
                <Textarea
                  rows={3}
                  placeholder="One comment per line…"
                  value={commentsText ?? ''}
                  onChange={(e) => onCommentsChange?.(e.target.value)}
                />
              </div>
            )}
          </Section>
        )
      })}

      {showReview && (
        <Section
          open={openKey === '__review'}
          onToggle={() => toggle('__review')}
          title="Review"
          icon={ClipboardCheck}
          badge={`${modules.reduce((n, m) => n + countSet(values, FIELD_GROUPS[m]), 0)} fields set`}
        >
          <ul className="space-y-2 text-sm">
            {modules.map((m) => {
              const defs = FIELD_GROUPS[m]
              const set = countSet(values, defs)
              return (
                <li key={m} className="flex items-center justify-between border-b py-1.5 last:border-0" style={{ borderColor: 'var(--border)' }}>
                  <span className="text-[var(--text-muted)]">{SECTION_META[m].title}</span>
                  <span className="font-medium">{set} of {defs.length} fields</span>
                </li>
              )
            })}
            {showComments && (
              <li className="flex items-center justify-between py-1.5">
                <span className="text-[var(--text-muted)]">Comments provided</span>
                <span className="font-medium">{commentCount}</span>
              </li>
            )}
          </ul>
          <p className="mt-3 text-xs text-[var(--text-muted)]">
            Empty fields fall back to sensible defaults, so you can analyse with as much or as
            little as you like.
          </p>
        </Section>
      )}
    </div>
  )
}
