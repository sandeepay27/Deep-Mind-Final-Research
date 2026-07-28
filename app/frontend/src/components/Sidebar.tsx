import { useEffect, useState } from 'react'
import { NavLink, useLocation } from 'react-router-dom'
import { AnimatePresence, motion } from 'motion/react'
import { ChevronDown, X, ShieldCheck } from 'lucide-react'
import { NAV, MODULE_NAV, isGroup, type NavLeaf, type NavGroup } from '@/lib/nav'
import { cn } from '@/lib/utils'

function leafClasses(isActive: boolean, collapsed: boolean, nested = false) {
  return cn(
    'group relative flex items-center rounded-[var(--radius-control)] text-sm font-medium transition-colors',
    collapsed ? 'justify-center px-0 py-2.5' : 'gap-3 px-3 py-2',
    nested && !collapsed && 'pl-3',
    isActive
      ? 'bg-cyan-600 text-white shadow-sm'
      : 'text-[var(--text-muted)] hover:bg-[var(--surface-2)] hover:text-[var(--text)]',
  )
}

function Tooltip({ label }: { label: string }) {
  return (
    <span
      role="tooltip"
      className="pointer-events-none absolute left-full top-1/2 z-50 ml-2 -translate-y-1/2 whitespace-nowrap rounded-md border px-2 py-1 text-xs font-medium opacity-0 shadow-[var(--shadow-card)] transition-opacity duration-150 group-hover:opacity-100"
      style={{ background: 'var(--overlay)', borderColor: 'var(--border)', color: 'var(--text)' }}
    >
      {label}
    </span>
  )
}

function Leaf({ leaf, collapsed, onNavigate, nested }: {
  leaf: NavLeaf
  collapsed: boolean
  onNavigate?: () => void
  nested?: boolean
}) {
  const Icon = leaf.icon
  return (
    <NavLink
      to={leaf.to}
      end={leaf.end}
      onClick={onNavigate}
      className={({ isActive }) => leafClasses(isActive, collapsed, nested)}
    >
      <Icon size={18} className="shrink-0" />
      {!collapsed && <span className="truncate">{leaf.label}</span>}
      {collapsed && <Tooltip label={leaf.label} />}
    </NavLink>
  )
}

function Group({ group, collapsed, onNavigate }: {
  group: NavGroup
  collapsed: boolean
  onNavigate?: () => void
}) {
  const location = useLocation()
  const groupActive = group.children.some((c) => location.pathname.startsWith(c.to))
  const [open, setOpen] = useState(groupActive)
  const Icon = group.icon

  useEffect(() => {
    if (groupActive) setOpen(true)
  }, [groupActive])

  // When collapsed the group header can't expand inline, so we flatten its leaves
  // to icon-only rows with tooltips.
  if (collapsed) {
    return (
      <div className="flex flex-col gap-1">
        {group.children.map((leaf) => (
          <Leaf key={leaf.to} leaf={leaf} collapsed onNavigate={onNavigate} />
        ))}
      </div>
    )
  }

  return (
    <div>
      <button
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        className={cn(
          'flex w-full items-center gap-3 rounded-[var(--radius-control)] px-3 py-2 text-sm font-medium transition-colors',
          groupActive ? 'text-[var(--text)]' : 'text-[var(--text-muted)] hover:bg-[var(--surface-2)] hover:text-[var(--text)]',
        )}
      >
        <Icon size={18} className="shrink-0" />
        <span className="flex-1 truncate text-left">{group.label}</span>
        <ChevronDown size={16} className={cn('shrink-0 transition-transform duration-200', open && 'rotate-180')} />
      </button>
      <AnimatePresence initial={false}>
        {open && (
          <motion.div
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: 'auto', opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.2, ease: 'easeInOut' }}
            className="overflow-hidden"
          >
            <div className="ml-3 mt-1 flex flex-col gap-1 border-l pl-2" style={{ borderColor: 'var(--border)' }}>
              {group.children.map((leaf) => (
                <Leaf key={leaf.to} leaf={leaf} collapsed={false} onNavigate={onNavigate} nested />
              ))}
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}

function NavItems({ collapsed, onNavigate }: { collapsed: boolean; onNavigate?: () => void }) {
  return (
    <nav className={cn('flex flex-1 flex-col gap-1 overflow-y-auto p-3', collapsed && 'items-stretch')}>
      {NAV.map((entry) =>
        isGroup(entry) ? (
          <Group key={entry.label} group={entry} collapsed={collapsed} onNavigate={onNavigate} />
        ) : (
          <Leaf key={entry.to} leaf={entry} collapsed={collapsed} onNavigate={onNavigate} />
        ),
      )}
    </nav>
  )
}

export function Sidebar({ collapsed, mobileOpen, onCloseMobile }: {
  collapsed: boolean
  mobileOpen: boolean
  onCloseMobile: () => void
}) {
  return (
    <>
      {/* desktop sidebar */}
      <aside
        className={cn(
          'sticky top-14 hidden h-[calc(100svh-3.5rem)] shrink-0 flex-col border-r bg-[var(--surface)] transition-[width] duration-200 md:flex',
          collapsed ? 'w-[4.75rem]' : 'w-64',
        )}
        style={{ borderColor: 'var(--border)' }}
      >
        <NavItems collapsed={collapsed} />
        {!collapsed && (
          <div className="p-3 text-[10px] leading-snug text-[var(--text-subtle)]">
            Detection across metadata, text, layout and behaviour signals.
          </div>
        )}
      </aside>

      {/* mobile drawer */}
      <AnimatePresence>
        {mobileOpen && (
          <div className="fixed inset-0 z-50 md:hidden">
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              transition={{ duration: 0.2 }}
              className="absolute inset-0 bg-black/50 backdrop-blur-sm"
              onClick={onCloseMobile}
            />
            <motion.aside
              initial={{ x: '-100%' }}
              animate={{ x: 0 }}
              exit={{ x: '-100%' }}
              transition={{ type: 'tween', duration: 0.25, ease: [0.22, 1, 0.36, 1] }}
              className="absolute left-0 top-0 flex h-full w-72 flex-col border-r bg-[var(--surface)]"
              style={{ borderColor: 'var(--border)' }}
            >
              <div className="flex items-center justify-between border-b p-4" style={{ borderColor: 'var(--border)' }}>
                <span className="flex items-center gap-2 font-semibold">
                  <ShieldCheck className="text-cyan-500" size={20} />
                  Navigation
                </span>
                <button onClick={onCloseMobile} className="rounded-md p-2 hover:bg-[var(--surface-2)]" aria-label="Close navigation">
                  <X size={18} />
                </button>
              </div>
              <NavItems collapsed={false} onNavigate={onCloseMobile} />
            </motion.aside>
          </div>
        )}
      </AnimatePresence>
    </>
  )
}

export { MODULE_NAV }
