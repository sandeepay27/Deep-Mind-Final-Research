import { useId } from 'react'
import type { Verdict } from '@/api/types'
import { useCountUp } from '@/lib/useCountUp'

// Colours resolve to concrete hex so SVG gradient stops stay valid in both themes.
function gaugeColors(verdict: Verdict | null): [string, string] {
  if (verdict === 'FAKE') return ['#ef6a5c', '#c0392b']
  if (verdict === 'REAL') return ['#34d399', '#16a34a']
  return ['#7b99c6', '#4f77b3']
}

export function Gauge({ probability, verdict, size = 168, label = 'fake probability', animate = true }: {
  probability: number
  verdict: Verdict | null
  size?: number
  label?: string
  animate?: boolean
}) {
  const gid = useId()
  const stroke = Math.round(size * 0.085)
  const r = (size - stroke) / 2
  const c = 2 * Math.PI * r
  const pct = Math.min(1, Math.max(0, probability))
  const [from, to] = gaugeColors(verdict)
  const shown = useCountUp(pct * 100, animate ? 900 : 0)

  return (
    <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} className="shrink-0" role="img"
      aria-label={`${Math.round(pct * 100)} percent ${label}`}>
      <defs>
        <linearGradient id={`grad-${gid}`} x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stopColor={from} />
          <stop offset="100%" stopColor={to} />
        </linearGradient>
      </defs>
      <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke="var(--surface-2)" strokeWidth={stroke} />
      <circle
        cx={size / 2} cy={size / 2} r={r} fill="none" stroke={`url(#grad-${gid})`} strokeWidth={stroke}
        strokeDasharray={c} strokeDashoffset={c * (1 - pct)} strokeLinecap="round"
        transform={`rotate(-90 ${size / 2} ${size / 2})`}
        style={{ transition: 'stroke-dashoffset 0.9s cubic-bezier(0.22,1,0.36,1)' }}
      />
      <text x="50%" y="46%" textAnchor="middle" dominantBaseline="middle"
        className="fill-[var(--text)] font-extrabold" style={{ fontSize: size * 0.185 }}>
        {Math.round(shown)}%
      </text>
      <text x="50%" y="63%" textAnchor="middle" dominantBaseline="middle"
        className="fill-[var(--text-muted)] font-medium uppercase tracking-wide" style={{ fontSize: size * 0.058 }}>
        {label}
      </text>
    </svg>
  )
}
