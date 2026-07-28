import { useMemo, useState } from 'react'
import { Link, useLocation, useNavigate } from 'react-router-dom'
import { motion } from 'motion/react'
import { ArrowLeft } from 'lucide-react'
import type { AnalyzeResponse, Weights } from '@/api/types'
import { VerdictCard } from '@/components/VerdictCard'
import { ScoreRadar } from '@/components/ScoreRadar'
import { ModuleBreakdown } from '@/components/ModuleBreakdown'
import { WeightSliders } from '@/components/WeightSliders'
import { ScreenshotTimeline } from '@/components/ScreenshotTimeline'
import { ExtractedFeaturesTable } from '@/components/ExtractedFeaturesTable'
import { WarningBanner } from '@/components/ErrorBanner'
import { Button } from '@/components/ui/Button'
import { Card, CardContent } from '@/components/ui/Card'
import { PlatformIcon, PLATFORM_LABELS } from '@/components/PlatformIcon'
import { recomputeFusion } from '@/lib/fusion'

export interface AnalyzeResultState {
  result: AnalyzeResponse
  weights: Weights
  useGbmFusion: boolean
}

const fade = (i: number) => ({
  initial: { opacity: 0, y: 12 },
  animate: { opacity: 1, y: 0 },
  transition: { duration: 0.35, delay: i * 0.06 },
})

export function AnalyzeResult() {
  const location = useLocation()
  const navigate = useNavigate()
  const state = location.state as AnalyzeResultState | null

  const [weights, setWeights] = useState<Weights>(state?.weights ?? {
    metadata: 0.35, text: 0.30, layout: 0.20, behaviour: 0.15,
  })
  const [useGbmFusion, setUseGbmFusion] = useState(state?.useGbmFusion ?? false)

  const liveResult = useMemo<AnalyzeResponse | null>(() => {
    if (!state) return null
    if (useGbmFusion) return state.result
    const recomputed = recomputeFusion(state.result.modules, weights)
    return { ...state.result, ...recomputed, weights_used: weights }
  }, [state, weights, useGbmFusion])

  if (!state || !liveResult) {
    return (
      <div className="space-y-4">
        <h1 className="text-2xl font-bold">No analysis result yet</h1>
        <Card>
          <CardContent className="py-10 text-center text-sm text-[var(--text-muted)]">
            <p className="mb-4">Run an analysis first to see results here.</p>
            <Button onClick={() => navigate('/complete-system')}>Go to Complete System</Button>
          </CardContent>
        </Card>
      </div>
    )
  }

  const availableCount = Object.values(liveResult.modules).filter((m) => m.available).length

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">Analysis result</h1>
          <p className="mt-1 flex items-center gap-1.5 text-sm text-[var(--text-muted)]">
            <PlatformIcon platform={liveResult.platform} size={14} />
            {PLATFORM_LABELS[liveResult.platform]} · {liveResult.source === 'live' ? 'live' : 'test data'} input
          </p>
        </div>
        <Link to="/complete-system" className="inline-flex items-center gap-1.5 text-sm font-medium text-[var(--brand)] hover:underline">
          <ArrowLeft size={16} /> New analysis
        </Link>
      </div>

      <WarningBanner messages={liveResult.warnings} />

      {liveResult.source === 'live' && (
        <ScreenshotTimeline steps={liveResult.steps} status={liveResult.collector_status} />
      )}

      <motion.div {...fade(0)}>
        <VerdictCard
          probability={liveResult.final_probability}
          verdict={liveResult.verdict}
          confidence={liveResult.confidence}
          note={liveResult.fusion_mode === 'gbm_experimental'
            ? 'Experimental combined score mode'
            : `Weighted average across ${availableCount} of 4 available checks`}
        />
      </motion.div>

      <motion.div {...fade(1)} className="grid gap-4 lg:grid-cols-2">
        <ScoreRadar modules={liveResult.modules} />
        <WeightSliders weights={weights} onChange={setWeights} modules={liveResult.modules} />
      </motion.div>

      <motion.label {...fade(2)} className="flex items-center gap-2.5 rounded-[var(--radius-control)] border p-3 text-sm"
        style={{ borderColor: 'var(--border)', background: 'var(--surface)' }}>
        <input
          type="checkbox"
          checked={useGbmFusion}
          onChange={(e) => setUseGbmFusion(e.target.checked)}
          className="h-4 w-4 accent-cyan-600"
        />
        Use the experimental combined score mode (only available when all four checks have results)
      </motion.label>

      {liveResult.extracted_features && (
        <motion.div {...fade(3)}>
          <ExtractedFeaturesTable features={liveResult.extracted_features} />
        </motion.div>
      )}

      <motion.div {...fade(4)}>
        <h2 className="mb-3 text-sm font-semibold">Module breakdown</h2>
        <ModuleBreakdown modules={liveResult.modules} />
      </motion.div>
    </div>
  )
}
