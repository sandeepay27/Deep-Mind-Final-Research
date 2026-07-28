import { useEffect, useState } from 'react'
import { Routes, Route, Navigate, useLocation } from 'react-router-dom'
import { AnimatePresence } from 'motion/react'
import { Header } from '@/components/Header'
import { Sidebar } from '@/components/Sidebar'
import { PageTransition } from '@/components/PageTransition'
import { Overview } from '@/pages/Overview'
import { CompleteSystem } from '@/pages/CompleteSystem'
import { AnalyzeResult } from '@/pages/AnalyzeResult'
import { ModuleMetadata } from '@/pages/ModuleMetadata'
import { ModuleText } from '@/pages/ModuleText'
import { ModuleLayout } from '@/pages/ModuleLayout'
import { ModuleBehaviour } from '@/pages/ModuleBehaviour'
import { ModuleResultPage } from '@/pages/ModuleResultPage'
import { CommentSpamPage } from '@/pages/CommentSpam'
import { Results } from '@/pages/Results'
import { About } from '@/pages/About'

function AnimatedRoutes() {
  const location = useLocation()
  return (
    <AnimatePresence mode="wait">
      <PageTransition key={location.pathname}>
        <Routes location={location}>
          <Route path="/" element={<Overview />} />
          <Route path="/complete-system" element={<CompleteSystem />} />
          {/* legacy path: Complete System used to live at "/" */}
          <Route path="/analyze/result" element={<AnalyzeResult />} />
          <Route path="/module/metadata" element={<ModuleMetadata />} />
          <Route path="/module/text" element={<ModuleText />} />
          <Route path="/module/layout" element={<ModuleLayout />} />
          <Route path="/module/behaviour" element={<ModuleBehaviour />} />
          <Route path="/module/:name/result" element={<ModuleResultPage />} />
          <Route path="/comment-spam" element={<CommentSpamPage />} />
          <Route path="/results" element={<Results />} />
          <Route path="/about" element={<About />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </PageTransition>
    </AnimatePresence>
  )
}

export default function App() {
  const [collapsed, setCollapsed] = useState(() => localStorage.getItem('sidebarCollapsed') === '1')
  const [mobileOpen, setMobileOpen] = useState(false)
  const location = useLocation()

  useEffect(() => {
    localStorage.setItem('sidebarCollapsed', collapsed ? '1' : '0')
  }, [collapsed])

  // close the mobile drawer on navigation
  useEffect(() => {
    setMobileOpen(false)
  }, [location.pathname])

  return (
    <div className="flex min-h-svh flex-col">
      <Header
        collapsed={collapsed}
        onToggleCollapse={() => setCollapsed((v) => !v)}
        onOpenMobile={() => setMobileOpen(true)}
      />
      <div className="flex flex-1 md:flex-row">
        <Sidebar collapsed={collapsed} mobileOpen={mobileOpen} onCloseMobile={() => setMobileOpen(false)} />
        <main className="flex-1 overflow-x-hidden">
          <div className="mx-auto max-w-6xl px-4 py-6 sm:px-6 lg:px-8">
            <AnimatedRoutes />
          </div>
        </main>
      </div>
    </div>
  )
}
