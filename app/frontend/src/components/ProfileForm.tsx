import type { FeatureMap } from '@/api/types'
import { type FieldDef } from '@/lib/fieldDefs'
import { Input, Textarea, Label } from '@/components/ui/Input'

// Renders a single profile feature field. Shared by the grouped accordion form.
export function ProfileField({ def, value, onChange }: {
  def: FieldDef
  value: FeatureMap[string]
  onChange: (v: FeatureMap[string]) => void
}) {
  if (def.type === 'boolean') {
    const checked = value === 1 || value === true
    return (
      <label className="flex items-center gap-2 rounded-[var(--radius-control)] border px-3 py-2.5 text-sm" style={{ borderColor: 'var(--border-strong)' }}>
        <input
          type="checkbox"
          checked={checked}
          onChange={(e) => onChange(e.target.checked ? 1 : 0)}
          className="h-4 w-4 accent-cyan-600"
        />
        <span>{def.label}</span>
      </label>
    )
  }
  if (def.type === 'textarea') {
    return (
      <div>
        <Label>{def.label}</Label>
        <Textarea
          rows={3}
          placeholder={def.placeholder}
          value={(value as string) ?? ''}
          onChange={(e) => onChange(e.target.value)}
        />
        {def.help && <p className="mt-1 text-[11px] text-[var(--text-muted)]">{def.help}</p>}
      </div>
    )
  }
  return (
    <div>
      <Label>{def.label}</Label>
      <Input
        type={def.type === 'number' ? 'number' : 'text'}
        placeholder={def.placeholder}
        value={value === null || value === undefined ? '' : String(value)}
        onChange={(e) => onChange(def.type === 'number'
          ? (e.target.value === '' ? undefined : Number(e.target.value))
          : e.target.value)}
      />
      {def.help && <p className="mt-1 text-[11px] text-[var(--text-muted)]">{def.help}</p>}
    </div>
  )
}
