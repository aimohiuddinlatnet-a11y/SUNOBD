import { describe, expect, it } from 'vitest'
import { readFileSync } from 'node:fs'
import { createI18n } from 'vue-i18n'
import en from '../../src/locales/en'
import bn from '../../src/locales/bn'

const KEYS = ['close', 'toggle', 'toggleTip', 'countIn', 'countInTip', 'countInAria', 'bars'] as const
type Dock = Record<string, string>
const dock = (m: unknown) => ((m as { editor: { studioDock: Dock } }).editor.studioDock)

describe('studio toolbar / dock strings are localized (B050)', () => {
  it('every key exists in en and bn, and bn differs from en', () => {
    for (const k of KEYS) {
      expect(typeof dock(en)[k]).toBe('string')
      expect(typeof dock(bn)[k]).toBe('string')
      expect(dock(bn)[k]).not.toBe(dock(en)[k])
    }
  })
  it('the count-in bar plural renders in both languages', () => {
    for (const [loc, msgs] of [['en', en], ['bn', bn]] as const) {
      const i18n = createI18n({ legacy: false, locale: loc, messages: { [loc]: msgs as never } })
      const t = i18n.global.t as (k: string, ...a: unknown[]) => string
      expect(t('editor.studioDock.bars', 1)).toMatch(/1|১/)
      expect(t('editor.studioDock.bars', { n: 4 }, 4)).toMatch(/4/)
    }
  })
  it('EditorPage and StudioDock no longer hard-code the English labels', () => {
    const page = readFileSync('src/views/editor/EditorPage.vue', 'utf8')
    const dockSrc = readFileSync('src/components/editor/StudioDock.vue', 'utf8')
    expect(page).not.toMatch(/>Record &amp; automate</)
    expect(page).not.toMatch(/aria-label="Count-in bars"/)
    expect(page).not.toMatch(/>\s*[1-4] bars?\s*</)
    expect(dockSrc).not.toMatch(/aria-label="Close"/)
  })
})

describe('markers panel strings are localized (B050)', () => {
  const KEYS = ['panel', 'add', 'prev', 'next', 'inLabel', 'goTo', 'nameAria', 'section', 'deleteAria', 'delete', 'empty', 'listAsText']
  const mk = (m: unknown) => ((m as { editor: { studioDock: { markers: Record<string, string> } } }).editor.studioDock.markers)
  it('every markers key exists in en and bn with the same {placeholders}', () => {
    const ph = (s: string) => (s.match(/\{\w+\}/g) ?? []).sort().join()
    for (const k of KEYS) {
      expect(typeof mk(en)[k]).toBe('string'); expect(typeof mk(bn)[k]).toBe('string')
      expect(mk(bn)[k]).not.toBe(mk(en)[k]); expect(ph(mk(bn)[k])).toBe(ph(mk(en)[k]))
    }
  })
  it('StudioDock no longer hard-codes the English marker labels', () => {
    const src = readFileSync('src/components/editor/StudioDock.vue', 'utf8')
    expect(src).not.toMatch(/>Add marker at playhead</); expect(src).not.toMatch(/>Previous</); expect(src).not.toMatch(/>No markers yet/)
  })
})
