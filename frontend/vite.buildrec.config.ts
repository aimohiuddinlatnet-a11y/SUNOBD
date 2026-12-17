import vue from '@vitejs/plugin-vue'
import tailwindcss from '@tailwindcss/vite'
import { defineConfig } from 'vite'
// temporary: the dev server for the build_rec live checks, proxying to its own temp backend (deleted afterwards)
export default defineConfig({ plugins: [vue(), tailwindcss()], server: { host: '127.0.0.1', port: 4271, strictPort: true, proxy: { '/api': { target: 'http://127.0.0.1:9071', changeOrigin: true } } } })
