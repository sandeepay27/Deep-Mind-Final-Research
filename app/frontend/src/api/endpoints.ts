import type {
  AnalyzeRequest, AnalyzeResponse, ModuleRequest, ModuleResponse, ModuleName,
  CollectRequest, CollectResponse, CommentSpamResponse, SampleProfile,
  MetricsResponse, HealthResponse, Module4Datasets, CsvRow,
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

export const getModule4Datasets = () => getJSON<Module4Datasets>('/results/module4_datasets.json')

async function getText(url: string): Promise<string> {
  const res = await fetch(url)
  if (!res.ok) throw new Error(`${res.status} ${res.statusText}`)
  return res.text()
}

/** Minimal CSV reader for the results/*.csv files — plain comma split, no quoted commas. */
export function parseCsv(text: string): CsvRow[] {
  const lines = text.trim().split(/\r?\n/).filter((l) => l.length > 0)
  if (lines.length === 0) return []
  const header = lines[0].split(',')
  return lines.slice(1).map((line) => {
    const cells = line.split(',')
    const row: CsvRow = {}
    header.forEach((h, i) => { row[h] = (cells[i] ?? '').trim() })
    return row
  })
}

export const getCsvText = (url: string) => getText(url)

export const getCsvRows = (url: string) => getText(url).then(parseCsv)
