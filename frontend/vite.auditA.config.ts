import vue from '@vitejs/plugin-vue'
import tailwindcss from '@tailwindcss/vite'
import { defineConfig } from 'vite'
export default defineConfig({
  plugins: [vue(), tailwindcss()],
  server: { port: 4190, host: '127.0.0.1', strictPort: true, proxy: { '/api': { target: 'http://127.0.0.1:9120', changeOrigin: true } } },
})
