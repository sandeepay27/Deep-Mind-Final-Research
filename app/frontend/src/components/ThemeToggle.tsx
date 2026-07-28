import { Sun, Moon } from 'lucide-react'
import { useTheme } from '@/lib/useTheme'
import { cn } from '@/lib/utils'

export function ThemeToggle({ className }: { className?: string }) {
  const { theme, toggleTheme } = useTheme()
  const isDark = theme === 'dark'

  return (
    <button
      onClick={toggleTheme}
      aria-label={`Switch to ${isDark ? 'light' : 'dark'} theme`}
      title={`Switch to ${isDark ? 'light' : 'dark'} theme`}
      className={cn(
        'relative inline-flex h-7 w-13 items-center rounded-full border transition-colors',
        isDark ? 'bg-navy-700' : 'bg-cyan-100',
        className,
      )}
      style={{ borderColor: 'var(--border)', width: '3.25rem' }}
    >
      <span
        className={cn(
          'absolute flex h-5.5 w-5.5 items-center justify-center rounded-full bg-white shadow transition-transform',
          isDark ? 'translate-x-[1.6rem]' : 'translate-x-0.5',
        )}
        style={{ height: '1.375rem', width: '1.375rem' }}
      >
        {isDark ? <Moon size={13} className="text-navy-700" /> : <Sun size={13} className="text-cyan-600" />}
      </span>
    </button>
  )
}
