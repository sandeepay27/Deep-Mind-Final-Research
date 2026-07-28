import { useState } from 'react'
import { useMutation } from '@tanstack/react-query'
import { motion } from 'motion/react'
import { BarChart, Bar, XAxis, YAxis, ResponsiveContainer, Tooltip, Cell } from 'recharts'
import { ShieldAlert, Flag } from 'lucide-react'
import { commentSpam } from '@/api/endpoints'
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from '@/components/ui/Card'
import { Textarea } from '@/components/ui/Input'
import { Button } from '@/components/ui/Button'
import { Gauge } from '@/components/Gauge'
import { StatCard } from '@/components/StatCard'
import { ErrorBanner } from '@/components/ErrorBanner'
import { COMMENT_SAMPLES } from '@/lib/commentSamples'
import { cn } from '@/lib/utils'

// green (clean) -> amber (borderline) -> red (spam)
function chipStyle(p: number) {
  if (p >= 0.6) return { background: 'var(--danger-bg)', color: 'var(--danger-text)', borderColor: 'var(--danger-border)' }
  if (p >= 0.4) return { background: 'var(--warning-bg)', color: 'var(--warning-text)', borderColor: 'var(--warning-border)' }
  return { background: 'var(--success-bg)', color: 'var(--success-text)', borderColor: 'var(--success-border)' }
}

const BINS = ['0 to 20', '20 to 40', '40 to 60', '60 to 80', '80 to 100']

export function CommentSpamPage() {
  const [text, setText] = useState('')
  const mutation = useMutation({
    mutationFn: (comments: string[]) => commentSpam(comments),
  })

  function run() {
    const comments = text.split('\n').map((c) => c.trim()).filter(Boolean)
    if (comments.length) mutation.mutate(comments)
  }

  function loadSample(comments: string[]) {
    mutation.reset()
    setText(comments.join('\n'))
  }

  function handleTextChange(v: string) {
    if (mutation.isError || mutation.isSuccess) mutation.reset()
    setText(v)
  }

  const result = mutation.data
  const flagged = result ? result.results.filter((r) => r.label === 'spam').length : 0

  const distribution = result
    ? BINS.map((label, i) => ({
        label,
        count: result.results.filter((r) => {
          const b = Math.min(4, Math.floor(r.spam_probability * 5))
          return b === i
        }).length,
      }))
    : []

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight">Comment Spam</h1>
        <p className="mt-1 text-sm text-[var(--text-muted)]">
          Scores each comment for spammy language and works out an overall spam ratio for the
          account. That ratio feeds directly into the Behaviour check.
        </p>
      </div>

      <Card>
        <CardHeader>
          <CardTitle>Paste comments</CardTitle>
          <CardDescription>One comment per line, or load a labelled sample set below.</CardDescription>
        </CardHeader>
        <CardContent className="space-y-3">
          <div className="flex flex-wrap gap-2">
            {COMMENT_SAMPLES.map((s) => (
              <button
                key={s.id}
                onClick={() => loadSample(s.comments)}
                className={cn(
                  'rounded-full border px-3 py-1 text-xs font-medium transition-colors hover:bg-[var(--surface-2)]',
                )}
                style={{ borderColor: 'var(--border-strong)' }}
              >
                {s.label}
              </button>
            ))}
          </div>
          <Textarea rows={7} placeholder="Paste comments, one per line…" value={text} onChange={(e) => handleTextChange(e.target.value)} />
          <Button onClick={run} disabled={mutation.isPending || !text.trim()}>
            <ShieldAlert size={16} /> {mutation.isPending ? 'Scoring…' : 'Score comments'}
          </Button>
        </CardContent>
      </Card>

      {mutation.isError && <ErrorBanner message={(mutation.error as Error).message} />}

      {result && (
        <motion.div
          initial={{ opacity: 0, y: 12 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.35 }}
          className="space-y-6"
        >
          <div className="grid gap-4 lg:grid-cols-3">
            <Card className="lg:col-span-1">
              <CardHeader><CardTitle>Account spam ratio</CardTitle></CardHeader>
              <CardContent className="flex items-center justify-center py-4">
                <Gauge
                  probability={result.mean_spam_prob ?? 0}
                  verdict={(result.mean_spam_prob ?? 0) >= 0.5 ? 'FAKE' : 'REAL'}
                  size={148}
                  label="spam ratio"
                />
              </CardContent>
            </Card>

            <div className="grid grid-cols-2 gap-4 lg:col-span-2">
              <StatCard label="Comments scored" value={result.n} />
              <StatCard
                label="Flagged as spam"
                value={flagged}
                icon={<Flag size={16} />}
                tone={flagged > 0 ? 'danger' : 'success'}
                meter={result.n ? flagged / result.n : 0}
              />
              <StatCard
                label="Mean spam probability"
                value={(result.mean_spam_prob ?? 0) * 100}
                suffix="%"
                tone="warning"
                meter={result.mean_spam_prob ?? 0}
              />
              <StatCard
                label="Share flagged"
                value={(result.fraction_flagged ?? 0) * 100}
                suffix="%"
                tone="danger"
                meter={result.fraction_flagged ?? 0}
              />
              <Card className="col-span-2">
                <CardHeader className="pb-1"><CardTitle className="text-sm">Probability distribution</CardTitle></CardHeader>
                <CardContent className="pt-1">
                  <div className="h-36 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={distribution} margin={{ left: -20, right: 8, top: 4, bottom: 0 }}>
                        <XAxis dataKey="label" tick={{ fill: 'var(--text-muted)', fontSize: 10 }} />
                        <YAxis allowDecimals={false} tick={{ fill: 'var(--text-subtle)', fontSize: 10 }} />
                        <Tooltip
                          cursor={{ fill: 'var(--surface-2)' }}
                          contentStyle={{ background: 'var(--overlay)', border: '1px solid var(--border)', borderRadius: 10, fontSize: 12 }}
                          formatter={(value) => [`${value} comments`, 'Count']}
                        />
                        <Bar dataKey="count" radius={[6, 6, 0, 0]}>
                          {distribution.map((_, i) => (
                            <Cell key={i} fill={i >= 3 ? '#c0392b' : i === 2 ? '#d97706' : '#16a34a'} />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </CardContent>
              </Card>
            </div>
          </div>

          <Card>
            <CardHeader><CardTitle>Per comment results</CardTitle></CardHeader>
            <CardContent className="space-y-2">
              {result.results.map((r, i) => (
                <div
                  key={i}
                  className="flex items-center justify-between gap-3 rounded-[var(--radius-control)] border px-3 py-2 text-sm"
                  style={{ borderColor: 'var(--border)' }}
                >
                  <span className="min-w-0 flex-1 truncate">{r.comment}</span>
                  <span
                    className="shrink-0 rounded-full border px-2.5 py-0.5 text-xs font-semibold"
                    style={chipStyle(r.spam_probability)}
                  >
                    {Math.round(r.spam_probability * 100)}% {r.label === 'spam' ? 'spam' : 'clean'}
                  </span>
                </div>
              ))}
            </CardContent>
          </Card>
        </motion.div>
      )}
    </div>
  )
}
