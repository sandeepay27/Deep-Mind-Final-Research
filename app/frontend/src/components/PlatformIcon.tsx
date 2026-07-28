import type { Platform } from '@/api/types'

// Simple inline platform marks so the UI needs no external image assets.
export function PlatformIcon({ platform, size = 18, className }: {
  platform: Platform
  size?: number
  className?: string
}) {
  const common = { width: size, height: size, viewBox: '0 0 24 24', className, 'aria-hidden': true }

  if (platform === 'instagram') {
    return (
      <svg {...common} fill="none" stroke="currentColor" strokeWidth={1.8} strokeLinecap="round" strokeLinejoin="round">
        <rect x="2.5" y="2.5" width="19" height="19" rx="5.5" />
        <circle cx="12" cy="12" r="4.2" />
        <circle cx="17.4" cy="6.6" r="1.1" fill="currentColor" stroke="none" />
      </svg>
    )
  }

  if (platform === 'facebook') {
    return (
      <svg {...common} fill="currentColor" stroke="none">
        <path d="M22 12a10 10 0 1 0-11.56 9.88v-6.99H7.9V12h2.54V9.8c0-2.5 1.49-3.89 3.78-3.89 1.09 0 2.24.2 2.24.2v2.46h-1.26c-1.24 0-1.63.77-1.63 1.56V12h2.78l-.44 2.89h-2.34v6.99A10 10 0 0 0 22 12Z" />
      </svg>
    )
  }

  // X (formerly Twitter)
  return (
    <svg {...common} fill="currentColor" stroke="none">
      <path d="M17.53 3H20.5l-6.49 7.42L21.75 21h-5.98l-4.68-6.12L5.7 21H2.72l6.94-7.93L2.5 3h6.13l4.23 5.6L17.53 3Zm-1.05 16.2h1.65L7.6 4.71H5.83L16.48 19.2Z" />
    </svg>
  )
}

export const PLATFORM_LABELS: Record<Platform, string> = {
  instagram: 'Instagram',
  facebook: 'Facebook',
  x: 'X',
}
