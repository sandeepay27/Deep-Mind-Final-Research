import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { BarChart, Bar, XAxis, YAxis, ResponsiveContainer, Tooltip, Cell } from 'recharts'
import { getMetrics } from '@/api/endpoints'
import type { MetricRow } from '@/api/types'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/Card'
import { Skeleton } from '@/components/ui/Skeleton'
import { ErrorBanner } from '@/components/ErrorBanner'
import { ImageLightbox } from '@/components/ImageLightbox'
import { Module4ResultsPanel } from '@/components/Module4ResultsPanel'
import { useCountUp } from '@/lib/useCountUp'

const CATEGORY_ORDER = ['module1', 'module2', 'module3', 'module4', 'comment_spam', 'fusion', 'overall'] as const
type Category = (typeof CATEGORY_ORDER)[number]

const CATEGORY_LABELS: Record<Category, string> = {
  module1: 'Module 1 Metadata',
  module2: 'Module 2 Text and Language',
  module3: 'Module 3 Layout and Assets',
  module4: 'Module 4 Behaviour',
  comment_spam: 'Comment Spam',
  fusion: 'Fusion combined score',
  overall: 'Overall comparison',
}

const MODEL_LABELS: Record<string, string> = {
  module1: 'Metadata',
  module2: 'Text and Language',
  module3: 'Layout and Assets',
  module4: 'Behaviour',
  comment_spam: 'Comment Spam',
  fusion: 'Fusion',
}

const SUFFIX_LABELS: Record<string, string> = {
  confusion: 'Confusion matrix',
  importance: 'Feature importance',
  pr: 'Precision and recall curve',
  roc: 'ROC curve',
  top_tokens: 'Top tokens',
  model_comparison: 'Model comparison',
  bss_distribution: 'Suspicion score distribution',
  comparison: 'Comparison',
}

const OVERALL_LABELS: Record<string, string> = {
  module_comparison: 'Module comparison',
  synthetic_vs_real_transfer: 'Simulated versus real transfer',
}

const METRIC_KEYS = [
  { key: 'auc', label: 'AUC' },
  { key: 'accuracy', label: 'Accuracy' },
  { key: 'f1', label: 'F1 Score' },
  { key: 'precision', label: 'Precision' },
  { key: 'recall', label: 'Recall' },
] as const

const MODEL_ORDER = ['module1', 'module2', 'module3', 'module4', 'comment_spam', 'fusion']

function categorize(filename: string): Category {
  const match = CATEGORY_ORDER.find((c) => c !== 'overall' && filename.startsWith(c))
  return match ?? 'overall'
}

function figureLabel(filename: string, category: Category): string {
  const stem = filename.replace(/\.png$/i, '')
  if (category === 'overall') return OVERALL_LABELS[stem] ?? stem.replace(/_/g, ' ')
  const suffix = stem.startsWith(`${category}_`) ? stem.slice(category.length + 1) : stem
  return SUFFIX_LABELS[suffix] ?? suffix.replace(/_/g, ' ')
}

function MetricBar({ label, value }: { label: string; value: number }) {
  const shown = useCountUp(value)
  return (
    <div>
      <div className="mb-1 flex items-center justify-between text-xs">
        <span className="text-[var(--text-muted)]">{label}</span>
        <span className="font-semibold tabular-nums">{shown.toFixed(3)}</span>
      </div>
      <div className="h-1.5 overflow-hidden rounded-full bg-[var(--surface-2)]">
        <div className="h-full rounded-full bg-cyan-500 transition-[width] duration-700" style={{ width: `${value * 100}%` }} />
      </div>
    </div>
  )
}

function ModelCard({ row }: { row: MetricRow }) {
  return (
    <Card hover>
      <CardHeader className="pb-2">
        <CardTitle className="text-sm">{MODEL_LABELS[row.module] ?? row.module}</CardTitle>
        <span className="text-[11px] text-[var(--text-muted)]">Tested on {row.n_test.toLocaleString()} accounts</span>
      </CardHeader>
      <CardContent className="space-y-2.5">
        {METRIC_KEYS.map((m) => <MetricBar key={m.key} label={m.label} value={row[m.key]} />)}
      </CardContent>
    </Card>
  )
}

export function Results() {
  const { data, isLoading, isError, error } = useQuery({ queryKey: ['metrics'], queryFn: getMetrics })
  const [lightbox, setLightbox] = useState<string | null>(null)

  const rowByModule = new Map(data?.rows.map((r) => [r.module, r]) ?? [])
  const orderedRows = MODEL_ORDER.map((m) => rowByModule.get(m)).filter(Boolean) as MetricRow[]

  const comparison = orderedRows.map((r) => ({
    module: MODEL_LABELS[r.module] ?? r.module,
    auc: Math.round(r.auc * 1000) / 1000,
  }))

  const grouped = data
    ? data.figures.reduce<Record<Category, string[]>>((acc, f) => {
        const filename = f.split('/').pop() ?? f
        const category = categorize(filename)
        acc[category] = [...(acc[category] ?? []), f]
        return acc
      }, {} as Record<Category, string[]>)
    : null

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight">Results and Metrics</h1>
        <p className="mt-1 text-sm text-[var(--text-muted)]">
          How accurately each check performs. The Metadata, Text and Layout checks were measured
          on real account data, the comment spam detector was measured on real comment data, and
          the Behaviour check and combined score model were validated using simulated example data.
        </p>
      </div>

      {isLoading && (
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {[0, 1, 2, 3, 4, 5].map((i) => <Skeleton key={i} className="h-52" />)}
        </div>
      )}
      {isError && <ErrorBanner message={(error as Error).message} />}

      {data && (
        <>
          {/* metric cards per model */}
          <section>
            <h2 className="mb-3 text-sm font-semibold uppercase tracking-wide text-[var(--text-muted)]">Model scorecards</h2>
            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
              {orderedRows.map((r) => <ModelCard key={r.module} row={r} />)}
            </div>
          </section>

          {/* comparison chart */}
          {comparison.length > 0 && (
            <Card>
              <CardHeader><CardTitle>AUC comparison across models</CardTitle></CardHeader>
              <CardContent>
                <div className="h-72 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={comparison} margin={{ left: -12, right: 12, top: 8, bottom: 8 }}>
                      <XAxis dataKey="module" tick={{ fill: 'var(--text-muted)', fontSize: 11 }} interval={0} angle={-12} textAnchor="end" height={54} />
                      <YAxis domain={[0, 1]} tick={{ fill: 'var(--text-subtle)', fontSize: 10 }} />
                      <Tooltip
                        cursor={{ fill: 'var(--surface-2)' }}
                        contentStyle={{ background: 'var(--overlay)', border: '1px solid var(--border)', borderRadius: 10, fontSize: 12 }}
                        formatter={(value) => [value, 'AUC']}
                      />
                      <Bar dataKey="auc" radius={[6, 6, 0, 0]} barSize={44}>
                        {comparison.map((_, i) => (
                          <Cell key={i} fill={i % 2 === 0 ? '#17a2b8' : '#2fbfd3'} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </CardContent>
            </Card>
          )}

          {/* figure galleries */}
          {grouped && CATEGORY_ORDER.filter((c) => grouped[c]?.length).map((category) => (
            category === 'module4' ? (
              <Card key={category}>
                <CardHeader><CardTitle>{CATEGORY_LABELS[category]}</CardTitle></CardHeader>
                <CardContent>
                  <Module4ResultsPanel figures={grouped.module4 ?? []} onZoom={setLightbox} />
                </CardContent>
              </Card>
            ) : (
            <Card key={category}>
              <CardHeader><CardTitle>{CATEGORY_LABELS[category]}</CardTitle></CardHeader>
              <CardContent className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
                {grouped[category].map((f) => {
                  const filename = f.split('/').pop() ?? f
                  const label = figureLabel(filename, category)
                  return (
                    <figure
                      key={f}
                      className="cursor-zoom-in overflow-hidden rounded-[var(--radius-control)] border transition-all hover:shadow-[var(--shadow-hover)]"
                      style={{ borderColor: 'var(--border)' }}
                      onClick={() => setLightbox(f)}
                    >
                      <img src={f} alt={label} className="w-full bg-white" loading="lazy" />
                      <figcaption className="px-2 py-1.5 text-center text-[11px] text-[var(--text-muted)]">
                        {label}
                      </figcaption>
                    </figure>
                  )
                })}
              </CardContent>
            </Card>
            )
          ))}
        </>
      )}

      {lightbox && <ImageLightbox src={lightbox} onClose={() => setLightbox(null)} />}
    </div>
  )
}
