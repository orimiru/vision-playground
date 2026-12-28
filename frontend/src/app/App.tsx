import { useEffect } from 'react'
import { Outlet, Route, Routes, useLocation } from 'react-router-dom'
import { Footer } from '@/components/Footer'
import { Header } from '@/components/Header'
import { DemoPage } from '@/pages/DemoPage'
import { Home } from '@/pages/Home'
import { NotFound } from '@/pages/NotFound'
import { Playground } from '@/pages/Playground'
import { About, Contact, Projects } from '@/pages/Static'

function Shell() {
  const { pathname } = useLocation()
  useEffect(() => {
    window.scrollTo(0, 0)
    if (!pathname.startsWith('/playground/')) document.title = 'Orimiru — Weaving perspectives into clarity'
  }, [pathname])
  return (
    <div className="flex min-h-dvh flex-col">
      <Header />
      <main className="flex-1">
        <Outlet />
      </main>
      <Footer />
    </div>
  )
}

export function App() {
  return (
    <Routes>
      <Route element={<Shell />}>
        <Route index element={<Home />} />
        <Route path="playground" element={<Playground />} />
        <Route path="playground/:demoId" element={<DemoPage />} />
        <Route path="projects" element={<Projects />} />
        <Route path="about" element={<About />} />
        <Route path="contact" element={<Contact />} />
        <Route path="*" element={<NotFound />} />
      </Route>
    </Routes>
  )
}
