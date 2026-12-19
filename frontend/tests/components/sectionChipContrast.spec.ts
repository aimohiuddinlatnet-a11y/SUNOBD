// D-R9-4: the Create lyrics sheet's "+ Verse" / "+ Chorus" section chips (title "[Verse]") failed axe color-contrast.
// The chip text is the section token (--sec-<type>-fg) and sat at 80% opacity, which blends it into the panel.
// These tests read the real CSS colour tokens (tokens.css for the dark and light sets, style.css @theme for the panel
// surfaces) and compute the WCAG contrast ratio with no opacity applied, in both themes.
import { describe, expect, it } from 'vitest'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { flushPromises } from '@vue/test-utils'
import LyricsSheet from '../../src/views/yue2/LyricsSheet.vue'
import { mountWith } from './helpers'

// jsdom has no layout observers; the sheet only uses them to fit its blocks, which this test does not measure.
if (!('ResizeObserver' in globalThis)) {
  (globalThis as unknown as { ResizeObserver: unknown }).ResizeObserver = class { observe() {} unobserve() {} disconnect() {} }
}

const root = join(process.cwd())
const tokensCss = readFileSync(join(root, 'src/theme/tokens.css'), 'utf8')
const styleCss = readFileSync(join(root, 'src/style.css'), 'utf8')

/** The `--name: value;` declarations inside the first block that starts with `selector {`. */
function block(css: string, selector: string): Record<string, string> {
  const start = css.indexOf(selector)
  if (start < 0) throw new Error(`no block ${selector}`)
  const open = css.indexOf('{', start)
  const close = css.indexOf('}', open)
  const out: Record<string, string> = {}
  for (const m of css.slice(open + 1, close).matchAll(/(--[\w-]+)\s*:\s*([^;]+);/g)) out[m[1]] = m[2].trim()
  return out
}

const DARK = { ...block(tokensCss, ':root {'), '--color-panel': block(styleCss, '@theme static {')['--color-panel'], '--color-panel-2': block(styleCss, '@theme static {')['--color-panel-2'] }
const LIGHT = { ...block(tokensCss, ":root[data-theme='light']") }

function hex(v: string): [number, number, number] {
  const h = v.trim().replace('#', '')
  if (!/^[0-9a-f]{6}$/i.test(h)) throw new Error(`not a 6-digit hex token: ${v}`)
  return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16)) as [number, number, number]
}
function luminance([r, g, b]: [number, number, number]): number {
  const [R, G, B] = [r, g, b].map((c) => { const s = c / 255; return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4 })
  return 0.2126 * R + 0.7152 * G + 0.0722 * B
}
function contrast(a: string, b: string): number {
  const [la, lb] = [luminance(hex(a)), luminance(hex(b))].sort((x, y) => y - x)
  return (la + 0.05) / (lb + 0.05)
}

const TYPES = ['intro', 'verse', 'pre', 'chorus', 'bridge', 'interlude', 'outro'] as const
const SURFACE = (theme: Record<string, string>) => theme['--color-panel-2']

describe('D-R9-4 section chip text meets 4.5:1 in both themes', () => {
  for (const [name, theme] of [['dark', DARK], ['light', LIGHT]] as const) {
    it(`every section token on the panel surface (${name})`, () => {
      const surfaces = [SURFACE(theme), theme['--color-panel']]
      for (const ty of TYPES) {
        const fg = theme[`--sec-${ty}-fg`]
        expect(fg, `--sec-${ty}-fg in ${name}`).toBeTruthy()
        for (const bg of surfaces) {
          expect(contrast(fg, bg), `${ty} ${fg} on ${bg} (${name})`).toBeGreaterThanOrEqual(4.5)
        }
      }
    })
  }
})

describe('D-R9-4 the rendered "+ Verse" chips carry no opacity and use the token colour', () => {
  it('the add-section chips in the Create lyrics sheet are fully opaque', async () => {
    const w = mountWith(LyricsSheet, { modelValue: '', view: 'blocks', inputId: 'lyrics-r9' }, 'en')
    await flushPromises()
    const chips = w.findAll('.ef-sheet-chips button')
    expect(chips.length).toBeGreaterThan(0)
    const verse = chips.find((c) => c.attributes('title') === '[Verse]')
    expect(verse, 'a [Verse] chip').toBeTruthy()
    for (const c of chips) {
      expect(c.classes().some((k) => /^(opacity-|hover:opacity-|focus-visible:opacity-)/.test(k)), c.attributes('title')).toBe(false)
    }
    // the colour is the section token itself (resolved by the stylesheet), not a blend
    expect(verse!.attributes('style')).toMatch(/color:\s*var\(--sec-verse-fg\)/)
    w.unmount()
  })
})
