import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter } from 'react-router-dom'
import { App } from './app/App'
import { initI18n } from './i18n'
import './styles/index.css'

initI18n()

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    {/* BASE_URL carries the GitHub Pages subpath; 404.html (a copy of index.html) covers deep links. */}
    <BrowserRouter basename={import.meta.env.BASE_URL.replace(/\/$/, '')}>
      <App />
    </BrowserRouter>
  </StrictMode>,
)
