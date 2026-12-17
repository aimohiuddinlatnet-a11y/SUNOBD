// B049: the editor toolbar's project-name input, the export-format select and the track-name input have accessible names;
// the studio dock's header wraps (no horizontal page overflow at 390 px).
import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'

const src = (p: string) => readFileSync(new URL(`../src/${p}`, import.meta.url), 'utf8')

test('B049 editor inputs carry accessible names from locale keys', () => {
  const page = src('views/editor/EditorPage.vue')
  assert.match(page, /:aria-label="t\('editor\.projectNameLabel'\)"/)
  assert.match(page, /<select v-model="exportFormat" :aria-label="t\('editor\.exportFormatLabel'\)"/)
  assert.match(src('components/editor/TimelineLane.vue'), /:aria-label="t\('timeline\.trackNameLabel'\)"/)
  const en = src('locales/en.ts')
  for (const k of ['projectNameLabel', 'exportFormatLabel', 'trackNameLabel']) assert.match(en, new RegExp(`${k}: '`))
})

test('B049 the studio dock header wraps instead of overflowing a 390 px screen', () => {
  assert.match(src('components/editor/StudioDock.vue'), /flex flex-wrap items-center gap-2">\s*<div class="flex min-w-0 flex-wrap items-center gap-2" role="tablist"/)
})
