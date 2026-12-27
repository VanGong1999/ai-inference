import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import {migratedCourseUrl} from './lib/docs-paths'
import App from './App'
import './styles/theme.css'
import './styles/library.css'

const course=migratedCourseUrl(window.location.href)
if(course)window.location.replace(course)
else createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
)
