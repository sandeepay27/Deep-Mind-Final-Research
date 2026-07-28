import { useState } from 'react'
import { useMutation } from '@tanstack/react-query'
import { useNavigate } from 'react-router-dom'
import { Sparkles } from 'lucide-react'
import { runModule } from '@/api/endpoints'
import type { FeatureMap, Mode, ModuleName, Platform, SampleProfile } from '@/api/types'
import { MODULE_LABELS } from '@/api/types'
import { InputChooser } from '@/components/InputChooser'
import { SampleProfileGrid } from '@/components/SampleProfileGrid'
import { GroupedProfileForm, countSet } from '@/components/GroupedProfileForm'
import { StickyActionBar } from '@/components/StickyActionBar'
import { ScreenshotTimeline } from '@/components/ScreenshotTimeline'
import { ErrorBanner } from '@/components/ErrorBanner'
import { PlatformIcon, PLATFORM_LABELS } from '@/components/PlatformIcon'
import { FIELD_GROUPS, MODULE_PURPOSE } from '@/lib/fieldDefs'
import type { ModuleResultState } from '@/pages/ModuleResultPage'

const MODULE_BLURB: Record<ModuleName, string> = {
  metadata: 'Looks at account statistics like followers, following, account age and posting activity to spot patterns typical of fake accounts.',
  text: "Reviews the account's username and bio text for spammy wording, unusual patterns and other suspicious signals.",
  layout: 'Checks how complete and consistent the profile looks, including a profile picture, cover photo and other typical profile elements.',
  behaviour: 'Looks at engagement patterns such as follow and comment activity to flag suspicious behaviour. Works best when comments are provided.',
}

export function ModulePage({ module }: { module: ModuleName }) {
  const navigate = useNavigate()
  const [mode, setMode] = useState<Mode>('manual')
  const [platform, setPlatform] = useState<Platform>('instagram')
  const [target, setTarget] = useState('')
  const [features, setFeatures] = useState<FeatureMap>({})
  const [commentsText, setCommentsText] = useState('')
  const [selectedSample, setSelectedSample] = useState<string | null>(null)

  const mutation = useMutation({
    mutationFn: (vars: { live: boolean }) =>
      runModule(module, {
        mode: vars.live ? 'live' : 'manual',
        platform,
        target: vars.live ? target : undefined,
        features,
        comments: commentsText.split('\n').map((c) => c.trim()).filter(Boolean),
      }),
    onSuccess: (result) => {
      const state: ModuleResultState = { result }
      navigate(`/module/${module}/result`, { state })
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

  const fieldsSet = countSet(features, FIELD_GROUPS[module])

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight">{MODULE_LABELS[module]}</h1>
        <p className="mt-1 text-sm text-[var(--text-muted)]">{MODULE_BLURB[module] ?? MODULE_PURPOSE[module]}</p>
      </div>

      <InputChooser
        mode={mode}
        onModeChange={handleModeChange}
        platform={platform}
        onPlatformChange={handlePlatformChange}
        target={target}
        onTargetChange={handleTargetChange}
        onFetchLive={() => mutation.mutate({ live: true })}
        fetching={mutation.isPending && mode === 'live'}
      />

      {mode === 'manual' && (
        <>
          <section>
            <h2 className="mb-1 text-sm font-semibold">Start from a sample profile</h2>
            <p className="mb-3 text-xs text-[var(--text-muted)]">
              Pick one to fill the fields instantly, then run this module.
            </p>
            <SampleProfileGrid platform={platform} selectedId={selectedSample} onSelect={handleSampleSelect} />
          </section>

          <section>
            <h2 className="mb-1 text-sm font-semibold">Or enter details manually</h2>
            <p className="mb-3 text-xs text-[var(--text-muted)]">
              Empty fields fall back to sensible defaults.
            </p>
            <GroupedProfileForm
              modules={[module]}
              values={features}
              onChange={handleFeatureChange}
              commentsText={commentsText}
              onCommentsChange={handleCommentsChange}
              showComments={module === 'behaviour'}
              showReview={false}
            />
          </section>

          {mutation.isError && <ErrorBanner message={(mutation.error as Error).message} />}

          <StickyActionBar
            summary={
              <span className="flex items-center gap-2">
                <PlatformIcon platform={platform} size={15} />
                <span className="font-medium text-[var(--text)]">{PLATFORM_LABELS[platform]}</span>
                <span aria-hidden>·</span>
                <span>{fieldsSet} of {FIELD_GROUPS[module].length} fields set</span>
              </span>
            }
            actionLabel={`Run ${MODULE_LABELS[module]}`}
            loadingLabel="Running…"
            icon={<Sparkles size={18} />}
            onAction={() => mutation.mutate({ live: false })}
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
