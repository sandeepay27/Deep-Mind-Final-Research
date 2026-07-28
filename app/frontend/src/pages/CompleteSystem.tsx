import { useState } from 'react'
import { useMutation } from '@tanstack/react-query'
import { useLocation, useNavigate } from 'react-router-dom'
import { Sparkles } from 'lucide-react'
import { analyze } from '@/api/endpoints'
import type { FeatureMap, Mode, Platform, SampleProfile } from '@/api/types'
import { DEFAULT_WEIGHTS } from '@/api/types'
import { InputChooser } from '@/components/InputChooser'
import { SampleProfileGrid } from '@/components/SampleProfileGrid'
import { GroupedProfileForm, countSet } from '@/components/GroupedProfileForm'
import { StickyActionBar } from '@/components/StickyActionBar'
import { ScreenshotTimeline } from '@/components/ScreenshotTimeline'
import { ErrorBanner } from '@/components/ErrorBanner'
import { PlatformIcon, PLATFORM_LABELS } from '@/components/PlatformIcon'
import { ALL_MODULE_NAMES, FIELD_GROUPS } from '@/lib/fieldDefs'
import type { AnalyzeResultState } from '@/pages/AnalyzeResult'

export interface CompleteSystemState {
  presetMode?: Mode
}

export function CompleteSystem() {
  const navigate = useNavigate()
  const location = useLocation()
  const preset = (location.state as CompleteSystemState | null)?.presetMode
  const [mode, setMode] = useState<Mode>(preset ?? 'manual')
  const [platform, setPlatform] = useState<Platform>('instagram')
  const [target, setTarget] = useState('')
  const [features, setFeatures] = useState<FeatureMap>({})
  const [commentsText, setCommentsText] = useState('')
  const [selectedSample, setSelectedSample] = useState<string | null>(null)
  const weights = DEFAULT_WEIGHTS
  const useGbmFusion = false

  const mutation = useMutation({
    mutationFn: (vars: { mode: Mode; live: boolean }) =>
      analyze({
        mode: vars.mode,
        platform,
        target: vars.live ? target : undefined,
        features,
        comments: commentsText.split('\n').map((c) => c.trim()).filter(Boolean),
        weights,
        use_gbm_fusion: useGbmFusion,
      }),
    onSuccess: (result) => {
      const state: AnalyzeResultState = { result, weights, useGbmFusion }
      navigate('/analyze/result', { state })
    },
  })

  function withReset<T extends unknown[]>(fn: (...args: T) => void) {
    return (...args: T) => {
      if (mutation.isError) mutation.reset()
      fn(...args)
    }
  }

  const handleModeChange = withReset(setMode)
  const handlePlatformChange = withReset((p: Platform) => { setPlatform(p); setSelectedSample(null) })
  const handleTargetChange = withReset(setTarget)
  const handleFeatureChange = withReset((k: string, v: FeatureMap[string]) => {
    setSelectedSample(null)
    setFeatures((f) => ({ ...f, [k]: v }))
  })
  const handleCommentsChange = withReset(setCommentsText)
  const handleSampleSelect = withReset((s: SampleProfile) => {
    setFeatures(s.features)
    setCommentsText(s.comments.join('\n'))
    setPlatform(s.platform)
    setSelectedSample(s.id)
  })

  const fieldsSet = ALL_MODULE_NAMES.reduce((n, m) => n + countSet(features, FIELD_GROUPS[m]), 0)
  const commentCount = commentsText.split('\n').map((c) => c.trim()).filter(Boolean).length

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight">Complete System</h1>
        <p className="mt-1 text-sm text-[var(--text-muted)]">
          Runs all four detection modules and combines them into a single verdict.
        </p>
      </div>

      <InputChooser
        mode={mode}
        onModeChange={handleModeChange}
        platform={platform}
        onPlatformChange={handlePlatformChange}
        target={target}
        onTargetChange={handleTargetChange}
        onFetchLive={() => mutation.mutate({ mode: 'live', live: true })}
        fetching={mutation.isPending && mode === 'live'}
      />

      {mode === 'manual' && (
        <>
          <section>
            <h2 className="mb-1 text-sm font-semibold">Start from a sample profile</h2>
            <p className="mb-3 text-xs text-[var(--text-muted)]">
              Pick one to fill every field instantly, then analyse.
            </p>
            <SampleProfileGrid platform={platform} selectedId={selectedSample} onSelect={handleSampleSelect} />
          </section>

          <section>
            <h2 className="mb-1 text-sm font-semibold">Or enter details manually</h2>
            <p className="mb-3 text-xs text-[var(--text-muted)]">
              Open a section to fill it in. Empty fields fall back to sensible defaults.
            </p>
            <GroupedProfileForm
              modules={ALL_MODULE_NAMES}
              values={features}
              onChange={handleFeatureChange}
              commentsText={commentsText}
              onCommentsChange={handleCommentsChange}
              showComments
            />
          </section>

          {mutation.isError && <ErrorBanner message={(mutation.error as Error).message} />}

          <StickyActionBar
            summary={
              <span className="flex items-center gap-2">
                <PlatformIcon platform={platform} size={15} />
                <span className="font-medium text-[var(--text)]">{PLATFORM_LABELS[platform]}</span>
                <span aria-hidden>·</span>
                <span>{fieldsSet} fields set</span>
                {commentCount > 0 && <><span aria-hidden>·</span><span>{commentCount} comments</span></>}
              </span>
            }
            actionLabel="Analyze"
            loadingLabel="Analysing…"
            icon={<Sparkles size={18} />}
            onAction={() => mutation.mutate({ mode: 'manual', live: false })}
            loading={mutation.isPending}
          />
        </>
      )}

      {mode === 'live' && (
        <>
          {mutation.isError && <ErrorBanner message={(mutation.error as Error).message} />}
          {mutation.isPending && <ScreenshotTimeline steps={[]} loading />}
        </>
      )}
    </div>
  )
}
