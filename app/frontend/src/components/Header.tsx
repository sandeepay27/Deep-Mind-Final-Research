import { Link, useLocation } from 'react-router-dom'
import { ShieldCheck, Menu, PanelLeftClose, PanelLeftOpen, ChevronRight } from 'lucide-react'
import { ThemeToggle } from '@/components/ThemeToggle'
import { buildCrumbs } from '@/lib/nav'
import { Fragment } from 'react'

export function Header({ collapsed, onToggleCollapse, onOpenMobile }: {
  collapsed: boolean
  onToggleCollapse: () => void
  onOpenMobile: () => void
}) {
  const { pathname } = useLocation()
  const crumbs = buildCrumbs(pathname)

  return (
    <header
      className="sticky top-0 z-40 flex h-14 shrink-0 items-center justify-between border-b bg-[var(--surface)]/95 px-4 backdrop-blur sm:px-6"
      style={{ borderColor: 'var(--border)' }}
    >
      <div className="flex min-w-0 items-center gap-2 sm:gap-3">
        <button
          onClick={onOpenMobile}
          className="rounded-md p-2 hover:bg-[var(--surface-2)] md:hidden"
          aria-label="Open navigation"
        >
          <Menu size={20} />
        </button>
        <button
          onClick={onToggleCollapse}
          className="hidden rounded-md p-2 text-[var(--text-muted)] hover:bg-[var(--surface-2)] hover:text-[var(--text)] md:inline-flex"
          aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
          title={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
        >
          {collapsed ? <PanelLeftOpen size={19} /> : <PanelLeftClose size={19} />}
        </button>

        <Link to="/" className="flex shrink-0 items-center gap-2 font-semibold">
          <ShieldCheck className="text-cyan-500" size={22} />
          <span className="text-base sm:text-lg">Fake Account Detector</span>
        </Link>

        {/* breadcrumb */}
        <nav aria-label="Breadcrumb" className="ml-2 hidden min-w-0 items-center gap-1 text-sm text-[var(--text-muted)] lg:flex">
          <ChevronRight size={14} className="shrink-0 text-[var(--text-subtle)]" />
          {crumbs.map((c, i) => {
            const last = i === crumbs.length - 1
            return (
              <Fragment key={`${c.label}-${i}`}>
                {i > 0 && <ChevronRight size={14} className="shrink-0 text-[var(--text-subtle)]" />}
                {c.to && !last ? (
                  <Link to={c.to} className="truncate hover:text-[var(--text)]">{c.label}</Link>
                ) : (
                  <span className={last ? 'truncate font-medium text-[var(--text)]' : 'truncate'}>{c.label}</span>
                )}
              </Fragment>
            )
          })}
        </nav>
      </div>

      <div className="flex items-center gap-3">
        <ThemeToggle />
      </div>
    </header>
  )
}
