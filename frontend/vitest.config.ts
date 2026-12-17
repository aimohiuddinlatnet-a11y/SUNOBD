// Component-test harness (WP-25E). Separate from `npm test` (node --test, pure logic): this one MOUNTS the real Vue
// components in jsdom with the real vue-i18n messages (en, bn) and drives them with user events.
import vue from '@vitejs/plugin-vue'
import { defineConfig } from 'vitest/config'

export default defineConfig({
  plugins: [vue()],
  test: {
    environment: 'jsdom',
    include: ['tests/components/**/*.spec.ts'],
    setupFiles: ['tests/components/setup.ts'],
  },
})
