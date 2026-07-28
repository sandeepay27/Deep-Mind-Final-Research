import { motion, useReducedMotion } from 'motion/react'

// Lightweight themed diagram: a profile input fans out to four modules, which
// converge on a fusion node that produces the final verdict. Pure inline SVG.
const MODULES = ['Metadata', 'Text and Language', 'Layout and Assets', 'Behaviour']

export function ArchitectureDiagram() {
  const reduce = useReducedMotion()
  const moduleY = [26, 92, 158, 224]
  const inputX = 20
  const inputW = 132
  const modX = 236
  const modW = 176
  const fusionX = 470
  const verdictX = 610

  const draw = (i: number) => ({
    initial: reduce ? {} : { pathLength: 0, opacity: 0 },
    animate: { pathLength: 1, opacity: 1 },
    transition: { duration: 0.7, delay: 0.15 + i * 0.08, ease: 'easeInOut' as const },
  })

  return (
    <div className="w-full overflow-x-auto">
      <svg viewBox="0 0 740 300" className="mx-auto h-auto w-full min-w-[640px] max-w-3xl" role="img"
        aria-label="Diagram: a profile input feeds four detection modules that combine in a fusion step to produce a verdict">
        <defs>
          <linearGradient id="arch-node" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="var(--surface)" />
            <stop offset="100%" stopColor="var(--surface-2)" />
          </linearGradient>
        </defs>

        {/* connectors: input -> modules */}
        {moduleY.map((y, i) => (
          <motion.path
            key={`in-${i}`}
            d={`M ${inputX + inputW} 150 C ${modX - 40} 150, ${modX - 40} ${y + 26}, ${modX} ${y + 26}`}
            fill="none" stroke="var(--border-strong)" strokeWidth={2} {...draw(i)}
          />
        ))}
        {/* connectors: modules -> fusion */}
        {moduleY.map((y, i) => (
          <motion.path
            key={`out-${i}`}
            d={`M ${modX + modW} ${y + 26} C ${fusionX - 40} ${y + 26}, ${fusionX - 40} 150, ${fusionX} 150`}
            fill="none" stroke="var(--brand)" strokeWidth={2} {...draw(i + 4)}
          />
        ))}
        {/* fusion -> verdict */}
        <motion.path
          d={`M ${fusionX + 60} 150 L ${verdictX} 150`}
          fill="none" stroke="var(--brand)" strokeWidth={2.5} {...draw(8)}
        />

        {/* input node */}
        <g>
          <rect x={inputX} y={120} width={inputW} height={60} rx={14} fill="url(#arch-node)" stroke="var(--border-strong)" />
          <text x={inputX + inputW / 2} y={146} textAnchor="middle" className="fill-[var(--text)]" style={{ fontSize: 14, fontWeight: 700 }}>Profile</text>
          <text x={inputX + inputW / 2} y={164} textAnchor="middle" className="fill-[var(--text-muted)]" style={{ fontSize: 11 }}>test data or live</text>
        </g>

        {/* module nodes */}
        {MODULES.map((m, i) => (
          <g key={m}>
            <rect x={modX} y={moduleY[i]} width={modW} height={52} rx={12} fill="url(#arch-node)" stroke="var(--border)" />
            <circle cx={modX + 20} cy={moduleY[i] + 26} r={5} fill="var(--brand)" />
            <text x={modX + 36} y={moduleY[i] + 31} className="fill-[var(--text)]" style={{ fontSize: 13, fontWeight: 600 }}>{m}</text>
          </g>
        ))}

        {/* fusion node */}
        <g>
          <circle cx={fusionX + 30} cy={150} r={44} fill="var(--brand-soft)" stroke="var(--brand)" strokeWidth={2} />
          <text x={fusionX + 30} y={147} textAnchor="middle" className="fill-[var(--brand)]" style={{ fontSize: 14, fontWeight: 800 }}>Fusion</text>
          <text x={fusionX + 30} y={164} textAnchor="middle" className="fill-[var(--text-muted)]" style={{ fontSize: 10 }}>weighted</text>
        </g>

        {/* verdict node */}
        <g>
          <rect x={verdictX} y={120} width={112} height={60} rx={14} fill="var(--surface)" stroke="var(--success-border)" strokeWidth={2} />
          <text x={verdictX + 56} y={146} textAnchor="middle" className="fill-[var(--text)]" style={{ fontSize: 14, fontWeight: 700 }}>Verdict</text>
          <text x={verdictX + 56} y={164} textAnchor="middle" className="fill-[var(--text-muted)]" style={{ fontSize: 11 }}>genuine or fake</text>
        </g>
      </svg>
    </div>
  )
}
