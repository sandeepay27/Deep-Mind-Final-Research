import { AlertTriangle } from 'lucide-react'

export function ErrorBanner({ message }: { message: string }) {
  return (
    <div
      className="flex items-start gap-2 rounded-lg border p-3 text-sm"
      style={{ background: 'var(--danger-bg)', borderColor: 'var(--danger-border)', color: 'var(--danger-text)' }}
    >
      <AlertTriangle size={16} className="mt-0.5 shrink-0" />
      <span>{message}</span>
    </div>
  )
}

export function WarningBanner({ messages }: { messages: string[] }) {
  if (messages.length === 0) return null
  return (
    <div
      className="flex items-start gap-2 rounded-lg border p-3 text-sm"
      style={{ background: 'var(--warning-bg)', borderColor: 'var(--warning-border)', color: 'var(--warning-text)' }}
    >
      <AlertTriangle size={16} className="mt-0.5 shrink-0" />
      <ul className="list-inside list-disc space-y-0.5">
        {messages.map((m, i) => <li key={i}>{m}</li>)}
      </ul>
    </div>
  )
}
