import { Link, useNavigate } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import { motion } from 'motion/react'
import { Sparkles, Globe2, ArrowRight, ShieldCheck } from 'lucide-react'
import { getMetrics } from '@/api/endpoints'
import { MODULE_LABELS, type ModuleName } from '@/api/types'
import { MODULE_NAV } from '@/lib/nav'
import { MODULE_PURPOSE } from '@/lib/fieldDefs'
import { Button } from '@/components/ui/Button'
import { Card, CardContent } from '@/components/ui/Card'
import { StatCard } from '@/components/StatCard'
import { Skeleton } from '@/components/ui/Skeleton'
import { ArchitectureDiagram } from '@/components/ArchitectureDiagram'
import type { CompleteSystemState } from '@/pages/CompleteSystem'

const METRIC_TO_MODULE: Record<string, ModuleName> = {
  module1: 'metadata',
  module2: 'text',
  module3: 'layout',
  module4: 'behaviour',
}

const MODULE_ORDER: ModuleName[] = ['metadata', 'text', 'layout', 'behaviour']

export function Overview() {
  const navigate = useNavigate()
  const { data, isLoading } = useQuery({ queryKey: ['metrics'], queryFn: getMetrics })

  const aucByModule = new Map<ModuleName, number>()
  data?.rows.forEach((r) => {
    const m = METRIC_TO_MODULE[r.module]
    if (m) aucByModule.set(m, r.auc)
  })

  function go(mode: 'manual' | 'live') {
    const state: CompleteSystemState = { presetMode: mode }
    navigate('/complete-system', { state })
  }

  return (
    <div className="space-y-8">
      {/* hero */}
      <Card className="overflow-hidden">
        <div
          className="relative px-6 py-10 sm:px-10 sm:py-14"
          style={{
            background:
              'radial-gradient(1200px 400px at 15% -10%, var(--brand-soft), transparent 60%), radial-gradient(900px 400px at 100% 120%, color-mix(in srgb, var(--brand) 10%, transparent), transparent 60%)',
          }}
        >
          <motion.div
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.4 }}
            className="max-w-2xl"
          >
            <span className="inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-semibold text-[var(--brand)]"
              style={{ borderColor: 'color-mix(in srgb, var(--brand) 35%, transparent)', background: 'var(--brand-soft)' }}>
              <ShieldCheck size={14} /> Multi module detection
            </span>
            <h1 className="mt-4 text-3xl font-extrabold tracking-tight sm:text-4xl">
              Spot fake social media accounts with confidence
            </h1>
            <p className="mt-3 text-base leading-relaxed text-[var(--text-muted)]">
              Four independent models read an account across metadata, text, layout and behaviour,
              then combine into one clear verdict. Try it with built in test data or fetch a live
              public profile.
            </p>
            <div className="mt-7 flex flex-col gap-3 sm:flex-row">
              <Button size="xl" onClick={() => go('manual')}>
                <Sparkles size={18} /> Use Test Data
              </Button>
              <Button size="xl" variant="outline" onClick={() => go('live')}>
                <Globe2 size={18} /> Fetch Live Profile
              </Button>
            </div>
          </motion.div>
        </div>
      </Card>

      {/* stats strip */}
      <section>
        <h2 className="mb-3 text-sm font-semibold uppercase tracking-wide text-[var(--text-muted)]">
          Model accuracy at a glance
        </h2>
        <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
          {isLoading
            ? MODULE_ORDER.map((m) => <Skeleton key={m} className="h-[104px]" />)
            : MODULE_ORDER.map((m) => {
                const auc = aucByModule.get(m) ?? 0
                return (
                  <StatCard
                    key={m}
                    label={`${MODULE_LABELS[m]} AUC`}
                    value={auc}
                    decimals={2}
                    meter={auc}
                    tone="brand"
                  />
                )
              })}
        </div>
      </section>

      {/* module cards */}
      <section>
        <h2 className="mb-3 text-sm font-semibold uppercase tracking-wide text-[var(--text-muted)]">
          The four detection modules
        </h2>
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {MODULE_NAV.map((leaf, i) => {
            const Icon = leaf.icon
            return (
              <motion.div
                key={leaf.to}
                initial={{ opacity: 0, y: 12 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.35, delay: i * 0.06 }}
              >
                <Link to={leaf.to} className="block h-full">
                  <Card hover className="flex h-full flex-col">
                    <CardContent className="flex flex-1 flex-col">
                      <span className="inline-flex h-11 w-11 items-center justify-center rounded-[var(--radius-control)]"
                        style={{ background: 'var(--brand-soft)', color: 'var(--brand)' }}>
                        <Icon size={22} />
                      </span>
                      <h3 className="mt-4 text-base font-semibold">{leaf.label}</h3>
                      <p className="mt-1.5 flex-1 text-sm leading-relaxed text-[var(--text-muted)]">
                        {MODULE_PURPOSE[MODULE_ORDER[i]]}
                      </p>
                      <span className="mt-4 inline-flex items-center gap-1 text-sm font-medium text-[var(--brand)]">
                        Run this module <ArrowRight size={15} />
                      </span>
                    </CardContent>
                  </Card>
                </Link>
              </motion.div>
            )
          })}
        </div>
      </section>

      {/* architecture */}
      <section>
        <h2 className="mb-3 text-sm font-semibold uppercase tracking-wide text-[var(--text-muted)]">
          How the system works
        </h2>
        <Card>
          <CardContent className="py-8">
            <ArchitectureDiagram />
          </CardContent>
        </Card>
      </section>
    </div>
  )
}
