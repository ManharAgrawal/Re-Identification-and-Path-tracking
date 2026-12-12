import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// API calls are proxied to the FastAPI backend so the frontend can use
// same-origin paths in dev. Backend: `uvicorn backend.app.main:app` on :8000.
const API_TARGET = process.env.VITE_API_TARGET || 'http://localhost:8000'

const apiPrefixes = [
  '/health', '/search', '/detect', '/gallery', '/images',
  '/identities', '/metrics',
]

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: Object.fromEntries(
      apiPrefixes.map(p => [p, { target: API_TARGET, changeOrigin: true }])
    ),
  },
})
