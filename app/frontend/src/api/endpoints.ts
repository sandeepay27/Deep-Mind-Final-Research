import type {
  AnalyzeRequest, AnalyzeResponse, ModuleRequest, ModuleResponse, ModuleName,
  CollectRequest, CollectResponse, CommentSpamResponse, SampleProfile,
  MetricsResponse, HealthResponse,
} from './types'

async function postJSON<TReq, TRes>(url: string, body: TReq): Promise<TRes> {
  const res = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  if (!res.ok) {
    let detail = res.statusText
    try {
      const j = await res.json()
      detail = j.detail ? JSON.stringify(j.detail) : detail
    } catch {
      // ignore
    }
    throw new Error(`${res.status} ${detail}`)
  }
  return res.json() as Promise<TRes>
}

async function getJSON<TRes>(url: string): Promise<TRes> {
  const res = await fetch(url)
  if (!res.ok) throw new Error(`${res.status} ${res.statusText}`)
  return res.json() as Promise<TRes>
}

export const analyze = (req: AnalyzeRequest) => postJSON<AnalyzeRequest, AnalyzeResponse>('/api/analyze', req)

export const runModule = (name: ModuleName, req: ModuleRequest) =>
  postJSON<ModuleRequest, ModuleResponse>(`/api/module/${name}`, req)

export const collect = (req: CollectRequest) => postJSON<CollectRequest, CollectResponse>('/api/collect', req)

export const commentSpam = (comments: string[]) =>
  postJSON<{ comments: string[] }, CommentSpamResponse>('/api/comment-spam', { comments })

export const getSamples = () => getJSON<SampleProfile[]>('/api/samples')

export const getMetrics = () => getJSON<MetricsResponse>('/api/metrics')

export const getHealth = () => getJSON<HealthResponse>('/api/health')
