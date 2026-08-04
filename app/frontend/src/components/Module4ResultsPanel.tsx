import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { getCsvRows, getModule4Datasets } from '@/api/endpoints'
import type { CsvRow, Module4Dataset, Module4SampleRow } from '@/api/types'
import { cn } from '@/lib/utils'

const TABS = ['comparison', 'final', 'datasets'] as const
type Tab = (typeof TABS)[number]

const TAB_LABELS: Record<Tab, string> = {
  comparison: 'Model Comparison',
  final: 'Final Model',
  datasets: 'Datasets',
}

const TAB_CAPTIONS: Record<Tab, string> = {
  comparison: 'Four mechanisms trained on the combined set, tested on the real holdout — XGBoost wins.',
  final: 'Shipped model = calibrated Optuna-tuned XGBoost; tuning lifted the real-holdout AUC 0.864 → 0.873.',
  datasets: 'Everything Module 4 was trained and evaluated on, and how each split is balanced.',
}

/** Figure stems (filename after `module4_`, minus `.png`) that belong to each tab, in display order. */
const TAB_FIGURES: Record<Tab, string[]> = {
  comparison: ['model_comparison', 'roc_comparison', 'pr_comparison', 'confusion_comparison'],
  final: ['roc', 'pr', 'confusion', 'importance', 'bss_distribution'],
  datasets: ['class_distribution', 'feature_distributions', 'correlation_heatmap', 'boxplots_by_class'],
}

const FIGURE_LABELS: Record<string, string> = {
  roc_comparison: 'ROC comparison (4 models)',
  pr_comparison: 'Precision-recall comparison (4 models)',
  confusion_comparison: 'Confusion matrices (4 models)',
  model_comparison: 'Model comparison',
  roc: 'ROC curve',
  pr: 'Precision-recall curve',
  confusion: 'Confusion matrix',
  importance: 'Feature importance',
  bss_distribution: 'Suspicion score distribution',
  class_distribution: 'Class distribution',
  feature_distributions: 'Feature distributions',
  correlation_heatmap: 'Correlation heatmap',
  boxplots_by_class: 'Feature boxplots by class',
}

const COMPARISON_COLUMNS = [
  { key: 'model', label: 'Model', numeric: false },
  { key: 'cv_roc_auc', label: 'CV ROC AUC', numeric: true },
  { key: 'test_accuracy', label: 'Accuracy', numeric: true },
  { key: 'test_precision', label: 'Precision', numeric: true },
  { key: 'test_recall', label: 'Recall', numeric: true },
  { key: 'test_f1', label: 'F1', numeric: true },
  { key: 'test_roc_auc', label: 'Test ROC AUC', numeric: true },
] as const

const FINAL_TILES = [
  { key: 'test_auc', label: 'AUC' },
  { key: 'acc', label: 'Accuracy' },
  { key: 'f1', label: 'F1' },
  { key: 'prec', label: 'Precision' },
  { key: 'rec', label: 'Recall' },
  { key: 'ap', label: 'Avg precision' },
] as const

const TUNED_COLUMNS = [
  { key: 'cv_auc', label: 'CV AUC' },
  { key: 'test_auc', label: 'Test AUC' },
  { key: 'f1', label: 'F1' },
  { key: 'prec', label: 'Precision' },
  { key: 'rec', label: 'Recall' },
  { key: 'acc', label: 'Accuracy' },
] as const

const SAMPLE_COLUMNS = [
  'platform',
  'caption_similarity_score',
  'content_similarity_score',
  'follow_unfollow_rate',
  'spam_comments_rate',
  'generic_comment_rate',
  'is_fake',
  'data_source',
] as const

function stemOf(url: string): string {
  const filename = url.split('/').pop() ?? url
  return filename.replace(/\.png$/i, '').replace(/^module4_/, '')
}

function fmt(value: string | undefined, digits = 3): string {
  if (value === undefined || value === '') return '—'
  const n = Number(value)
  return Number.isFinite(n) ? n.toFixed(digits) : value
}

function cell(value: number | string | null): string {
  if (value === null || value === undefined || value === '') return '—'
  return typeof value === 'number' ? String(Math.round(value * 1000) / 1000) : value
}

function TableShell({ children }: { children: React.ReactNode }) {
  return (
    <div className="overflow-x-auto rounded-[var(--radius-control)] border" style={{ borderColor: 'var(--border)' }}>
      <table className="w-full text-left text-xs tabular-nums">{children}</table>
    </div>
  )
}

function FigureGrid({ figures, onZoom }: { figures: string[]; onZoom: (src: string) => void }) {
  if (figures.length === 0) {
    return <p className="text-xs text-[var(--text-muted)]">No figures available for this view.</p>
  }
  return (
    <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
      {figures.map((f) => {
        const label = FIGURE_LABELS[stemOf(f)] ?? stemOf(f).replace(/_/g, ' ')
        return (
          <figure
            key={f}
            className="cursor-zoom-in overflow-hidden rounded-[var(--radius-control)] border transition-all hover:shadow-[var(--shadow-hover)]"
            style={{ borderColor: 'var(--border)' }}
            onClick={() => onZoom(f)}
          >
            <img src={f} alt={label} className="w-full bg-white" loading="lazy" />
            <figcaption className="px-2 py-1.5 text-center text-[11px] text-[var(--text-muted)]">{label}</figcaption>
          </figure>
        )
      })}
    </div>
  )
}

function ComparisonTable() {
  const { data, isError } = useQuery({
    queryKey: ['module4', 'comparison-metrics'],
    queryFn: () => getCsvRows('/results/module4_comparison_metrics.csv'),
  })
  if (isError) return <p className="text-xs text-[var(--text-muted)]">Per-mechanism metrics unavailable.</p>
  if (!data) return null

  // The winner is the row with the highest held-out ROC AUC (XGBoost).
  const bestAuc = Math.max(...data.map((r) => Number(r.test_roc_auc) || 0))

  return (
    <TableShell>
      <thead>
        <tr className="border-b" style={{ borderColor: 'var(--border)' }}>
          {COMPARISON_COLUMNS.map((c) => (
            <th
              key={c.key}
              className={cn('px-3 py-2 font-semibold text-[var(--text-muted)]', c.numeric && 'text-right')}
            >
              {c.label}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {data.map((row) => {
          const isBest = (Number(row.test_roc_auc) || 0) === bestAuc
          return (
            <tr
              key={row.model}
              className={cn('border-b last:border-b-0', isBest && 'bg-cyan-500/10 font-semibold')}
              style={{ borderColor: 'var(--border)' }}
            >
              {COMPARISON_COLUMNS.map((c) => (
                <td key={c.key} className={cn('px-3 py-2', c.numeric && 'text-right')}>
                  {c.numeric ? fmt(row[c.key]) : row[c.key]}
                  {!c.numeric && isBest && (
                    <span className="ml-2 rounded-full bg-cyan-600 px-1.5 py-0.5 text-[10px] font-semibold text-white">
                      selected
                    </span>
                  )}
                </td>
              ))}
            </tr>
          )
        })}
      </tbody>
    </TableShell>
  )
}

function FinalMetrics() {
  const final = useQuery({
    queryKey: ['module4', 'final-metrics'],
    queryFn: () => getCsvRows('/results/module4_final_metrics.csv'),
  })
  const tuned = useQuery({
    queryKey: ['module4', 'xgb-default-vs-tuned'],
    queryFn: () => getCsvRows('/results/module4_xgb_default_vs_tuned.csv'),
  })

  const shipped: CsvRow | undefined = final.data?.[0]
  // The default-vs-tuned CSV has an unnamed index column holding the model name.
  const tunedNameKey = tuned.data?.[0] ? Object.keys(tuned.data[0])[0] : ''

  return (
    <div className="space-y-4">
      {shipped && (
        <div>
          <p className="mb-2 text-xs font-semibold uppercase tracking-wide text-[var(--text-muted)]">
            Shipped model — {shipped.shipped_model}
          </p>
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-6">
            {FINAL_TILES.map((t) => (
              <div
                key={t.key}
                className="rounded-[var(--radius-control)] border bg-[var(--surface-2)] px-3 py-2"
                style={{ borderColor: 'var(--border)' }}
              >
                <div className="text-[10px] uppercase tracking-wide text-[var(--text-muted)]">{t.label}</div>
                <div className="text-lg font-semibold tabular-nums text-cyan-500">{fmt(shipped[t.key])}</div>
              </div>
            ))}
          </div>
        </div>
      )}

      {tuned.data && tuned.data.length > 0 && (
        <div>
          <p className="mb-2 text-xs font-semibold uppercase tracking-wide text-[var(--text-muted)]">
            Default versus Optuna-tuned XGBoost
          </p>
          <TableShell>
            <thead>
              <tr className="border-b" style={{ borderColor: 'var(--border)' }}>
                <th className="px-3 py-2 font-semibold text-[var(--text-muted)]">Model</th>
                {TUNED_COLUMNS.map((c) => (
                  <th key={c.key} className="px-3 py-2 text-right font-semibold text-[var(--text-muted)]">
                    {c.label}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {tuned.data.map((row) => (
                <tr
                  key={row[tunedNameKey]}
                  className="border-b last:border-b-0"
                  style={{ borderColor: 'var(--border)' }}
                >
                  <td className="px-3 py-2">{row[tunedNameKey]}</td>
                  {TUNED_COLUMNS.map((c) => (
                    <td key={c.key} className="px-3 py-2 text-right">{fmt(row[c.key], 4)}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </TableShell>
        </div>
      )}
    </div>
  )
}

function BalanceBar({ genuine, fake }: { genuine: number; fake: number }) {
  const total = genuine + fake || 1
  const pct = (genuine / total) * 100
  return (
    <div className="flex items-center gap-2">
      <div className="h-1.5 w-24 overflow-hidden rounded-full bg-rose-400/70" title={`${genuine} genuine / ${fake} fake`}>
        <div className="h-full bg-cyan-500" style={{ width: `${pct}%` }} />
      </div>
      <span className="text-[10px] text-[var(--text-muted)]">{Math.round(pct)}% genuine</span>
    </div>
  )
}

function SamplePreview({ dataset }: { dataset: Module4Dataset }) {
  const [open, setOpen] = useState(false)
  return (
    <div>
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="text-xs font-medium text-cyan-500 hover:underline"
        aria-expanded={open}
      >
        {open ? 'Hide' : 'Show'} sample rows from {dataset.file}
      </button>
      {open && (
        <div className="mt-2">
          <TableShell>
            <thead>
              <tr className="border-b" style={{ borderColor: 'var(--border)' }}>
                {SAMPLE_COLUMNS.map((c) => (
                  <th key={c} className="whitespace-nowrap px-3 py-2 font-semibold text-[var(--text-muted)]">
                    {c.replace(/_/g, ' ')}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {dataset.sample.map((row: Module4SampleRow, i) => (
                <tr key={i} className="border-b last:border-b-0" style={{ borderColor: 'var(--border)' }}>
                  {SAMPLE_COLUMNS.map((c) => (
                    <td key={c} className="whitespace-nowrap px-3 py-2">{cell(row[c])}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </TableShell>
        </div>
      )}
    </div>
  )
}

function DatasetsTable() {
  const { data, isError } = useQuery({ queryKey: ['module4', 'datasets'], queryFn: getModule4Datasets })
  if (isError) return <p className="text-xs text-[var(--text-muted)]">Dataset summary unavailable.</p>
  if (!data) return null

  const combined = data.datasets.find((d) => d.key === 'combined')

  return (
    <div className="space-y-3">
      <TableShell>
        <thead>
          <tr className="border-b" style={{ borderColor: 'var(--border)' }}>
            <th className="px-3 py-2 font-semibold text-[var(--text-muted)]">Split</th>
            <th className="px-3 py-2 text-right font-semibold text-[var(--text-muted)]">Rows</th>
            <th className="px-3 py-2 text-right font-semibold text-[var(--text-muted)]">Genuine</th>
            <th className="px-3 py-2 text-right font-semibold text-[var(--text-muted)]">Fake</th>
            <th className="px-3 py-2 font-semibold text-[var(--text-muted)]">Balance</th>
            <th className="px-3 py-2 font-semibold text-[var(--text-muted)]">Source</th>
            <th className="px-3 py-2 font-semibold text-[var(--text-muted)]">Note</th>
          </tr>
        </thead>
        <tbody>
          {data.datasets.map((d) => (
            <tr key={d.key} className="border-b last:border-b-0" style={{ borderColor: 'var(--border)' }}>
              <td className="whitespace-nowrap px-3 py-2 font-medium">{d.key}</td>
              <td className="px-3 py-2 text-right">{d.rows.toLocaleString()}</td>
              <td className="px-3 py-2 text-right">{d.genuine.toLocaleString()}</td>
              <td className="px-3 py-2 text-right">{d.fake.toLocaleString()}</td>
              <td className="px-3 py-2"><BalanceBar genuine={d.genuine} fake={d.fake} /></td>
              <td className="whitespace-nowrap px-3 py-2 text-[var(--text-muted)]">{d.source}</td>
              <td className="px-3 py-2 text-[var(--text-muted)]">{d.note}</td>
            </tr>
          ))}
        </tbody>
      </TableShell>
      {combined && <SamplePreview dataset={combined} />}
    </div>
  )
}

export function Module4ResultsPanel({
  figures,
  onZoom,
}: {
  figures: string[]
  onZoom: (src: string) => void
}) {
  const [tab, setTab] = useState<Tab>('comparison')

  const byStem = new Map(figures.map((f) => [stemOf(f), f]))
  const tabFigures = TAB_FIGURES[tab]
    .map((stem) => byStem.get(stem))
    .filter((f): f is string => Boolean(f))

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap gap-2" role="tablist" aria-label="Module 4 views">
        {TABS.map((t) => (
          <button
            key={t}
            type="button"
            role="tab"
            aria-selected={tab === t}
            onClick={() => setTab(t)}
            className={cn(
              'rounded-[var(--radius-control)] px-3 py-2 text-sm font-medium transition-colors',
              tab === t
                ? 'bg-cyan-600 text-white shadow-sm'
                : 'text-[var(--text-muted)] hover:bg-[var(--surface-2)] hover:text-[var(--text)]',
            )}
          >
            {TAB_LABELS[t]}
          </button>
        ))}
      </div>

      <p className="text-xs text-[var(--text-muted)]">{TAB_CAPTIONS[tab]}</p>

      {tab === 'datasets' && <DatasetsTable />}

      <FigureGrid figures={tabFigures} onZoom={onZoom} />

      {tab === 'comparison' && <ComparisonTable />}
      {tab === 'final' && <FinalMetrics />}
    </div>
  )
}
