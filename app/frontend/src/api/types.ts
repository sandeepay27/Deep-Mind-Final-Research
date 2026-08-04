// Hand-written ergonomic types layered on top of the generated OpenAPI schema
// (schema.d.ts). The backend's `features`/`extracted_features` fields are typed
// as `dict[str, Any]` in Pydantic, which openapi-typescript widens to
// `Record<string, never>` — these aliases restore a usable shape for the UI.

export type Platform = 'instagram' | 'facebook' | 'x'
export type Mode = 'manual' | 'live'
export type ModuleName = 'metadata' | 'text' | 'layout' | 'behaviour'
export type Verdict = 'FAKE' | 'REAL'
export type Confidence = 'HIGH' | 'MEDIUM'

export type FeatureValue = string | number | boolean | null | undefined
export type FeatureMap = Record<string, FeatureValue>

export interface Weights {
  metadata: number
  text: number
  layout: number
  behaviour: number
  [key: string]: number
}

export interface StepInfo {
  step: string
  screenshot: string | null
  ok: boolean
  error?: string | null
}

export interface ModuleResult {
  probability: number | null
  verdict: Verdict | null
  confidence: Confidence | null
  available: boolean
  top_features: string[]
  note?: string | null
}

export interface AnalyzeRequest {
  mode: Mode
  platform: Platform
  target?: string | null
  features?: FeatureMap
  comments?: string[]
  weights?: Weights
  use_gbm_fusion?: boolean
}

export interface AnalyzeResponse {
  final_probability: number
  verdict: Verdict
  confidence: Confidence
  platform: Platform
  source: Mode
  modules: Record<ModuleName, ModuleResult>
  weights_used: Record<string, number>
  fusion_mode: string
  gbm_fusion: { final_probability: number; verdict: Verdict; confidence: Confidence; note?: string } | null
  extracted_features: FeatureMap | null
  screenshots: string[]
  steps: StepInfo[]
  collector_status: string | null
  warnings: string[]
}

export interface ModuleRequest {
  mode: Mode
  platform: Platform
  target?: string | null
  features?: FeatureMap
  comments?: string[]
}

export interface ModuleResponse {
  module: ModuleName
  result: ModuleResult
  extracted_features: FeatureMap | null
  screenshots: string[]
  steps: StepInfo[]
  collector_status: string | null
  warnings: string[]
}

export interface CollectRequest {
  platform: Platform
  target: string
}

export interface CollectResponse {
  status: string
  platform: Platform
  identifier: string
  raw_fields: FeatureMap
  screenshots: string[]
  steps: StepInfo[]
  errors: string[]
}

export interface CommentResult {
  comment: string
  spam_probability: number
  label: 'spam' | 'ham'
}

export interface CommentSpamResponse {
  results: CommentResult[]
  mean_spam_prob: number | null
  fraction_flagged: number | null
  n: number
}

export interface SampleProfile {
  id: string
  label: string
  platform: Platform
  is_fake_label: 'real' | 'fake'
  features: FeatureMap
  comments: string[]
}

export interface MetricRow {
  module: string
  auc: number
  accuracy: number
  f1: number
  precision: number
  recall: number
  n_test: number
}

export interface MetricsResponse {
  rows: MetricRow[]
  figures: string[]
  results_md_url: string
}

/** One parsed row of a results/*.csv file — every cell stays a string. */
export type CsvRow = Record<string, string>

export interface Module4SampleRow {
  platform: string | null
  caption_similarity_score: number | null
  content_similarity_score: number | null
  follow_unfollow_rate: number | null
  spam_comments_rate: number | null
  generic_comment_rate: number | null
  is_fake: number
  data_source: string | null
}

export interface Module4Dataset {
  key: string
  file: string
  note: string
  rows: number
  genuine: number
  fake: number
  source: string
  sample: Module4SampleRow[]
}

export interface Module4Datasets {
  features: string[]
  target: string
  datasets: Module4Dataset[]
}

export interface HealthResponse {
  status: string
  models: Record<string, boolean>
  errors: Record<string, string>
}

export const DEFAULT_WEIGHTS: Weights = { metadata: 0.35, text: 0.30, layout: 0.20, behaviour: 0.15 }

export const MODULE_LABELS: Record<ModuleName, string> = {
  metadata: 'Metadata',
  text: 'Text and Language',
  layout: 'Layout and Assets',
  behaviour: 'Behaviour',
}
