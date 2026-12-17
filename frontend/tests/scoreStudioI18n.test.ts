// WP-25F: Score Studio localisation guard.
//  1. Bangla has every Score Studio key English has (and no extra), with the same {placeholders}.
//  2. No Score Studio template carries hard-coded user-facing text or attribute text.
//  3. No template prints a backend-supplied field (reason, step, status, message ...) except through the translating
//     components (CodeText, TechDetail) or a labelOf() lookup, so a raw internal identifier cannot reach the screen.
//  4. Script blocks contain no hard-coded user-facing sentence.
import { test } from 'node:test'
import { register } from 'node:module'
import { readFile, readdir } from 'node:fs/promises'
import assert from 'node:assert/strict'
import { parse } from '@vue/compiler-sfc'

register('data:text/javascript,' + encodeURIComponent(`
export async function resolve(specifier, context, next) {
  try { return await next(specifier, context) } catch (err) {
    if (err.code !== 'ERR_MODULE_NOT_FOUND' || !/^\\.\\.?\\//.test(specifier)) throw err
    try { return await next(specifier + '.ts', context) } catch { return next(specifier + '/index.ts', context) }
  }
}`))

type Tree = Record<string, unknown>
const flat = (o: Tree, p = ''): Record<string, string> => Object.entries(o).reduce((acc, [k, v]) => {
  const path = p ? `${p}.${k}` : k
  return v && typeof v === 'object' && !Array.isArray(v) ? { ...acc, ...flat(v as Tree, path) } : { ...acc, [path]: String(v) }
}, {} as Record<string, string>)
const en = flat(((await import('../src/locales/en.ts')).default as Tree).scoreStudio as Tree)
const bn = flat(((await import('../src/locales/bn.ts')).default as Tree).scoreStudio as Tree)
const holders = (s: string) => [...s.matchAll(/\{(\w+)\}/g)].map((m) => m[1]).sort().join(',')

test('Bangla has every Score Studio key that English has, and no extra key', () => {
  assert.deepEqual(Object.keys(en).filter((k) => !(k in bn)), [], 'keys missing in bn')
  assert.deepEqual(Object.keys(bn).filter((k) => !(k in en)), [], 'bn keys that en lacks')
})
test('Bangla keeps the same {placeholders} as English, and no Bangla string is empty', () => {
  const bad = Object.keys(en).filter((k) => k in bn && holders(en[k]) !== holders(bn[k]))
  assert.deepEqual(bad.map((k) => `${k}: en{${holders(en[k])}} bn{${holders(bn[k])}}`), [])
  assert.deepEqual(Object.keys(bn).filter((k) => !bn[k].trim()), [])
})
test('Bangla strings are Bangla (contain Bangla script) unless they are only units, numbers or symbols', () => {
  const noBangla = Object.entries(bn).filter(([, v]) => !/[ঀ-৿]/.test(v) && /[A-Za-z]{5,}/.test(v.replace(/\{\w+\}/g, '')))
  // allowed: pure technical tokens kept in English by convention
  const allowed = /^(BPM|FFmpeg|bpm|\{v\} bpm)$/
  assert.deepEqual(noBangla.filter(([, v]) => !allowed.test(v)).map(([k, v]) => `${k}=${v}`), [])
})

const root = new URL('../src/', import.meta.url)
const files = ['views/ScoreStudioPage.vue', ...(await readdir(new URL('components/score/studio/', root))).filter((f) => f.endsWith('.vue')).map((f) => `components/score/studio/${f}`)]

type Node = { type: number; tag?: string; content?: unknown; children?: Node[]; props?: any[]; loc: { source: string } }
function walk(n: Node, fn: (n: Node) => void) { fn(n); for (const c of n.children ?? []) if (typeof c === 'object') walk(c, fn) }

const parsed = await Promise.all(files.map(async (f) => ({ f, sfc: parse(await readFile(new URL(f, root), 'utf8'), { filename: f }).descriptor })))

test('no Score Studio template has hard-coded user-facing text or attribute text', () => {
  const found: string[] = []
  const FORMAT_NAMES = new Set(['CSV', 'JSON']) // file-format names, the same in every language
  const ATTRS = new Set(['title', 'aria-label', 'placeholder', 'alt', 'aria-description', 'aria-valuetext', 'label'])
  for (const { f, sfc } of parsed) {
    const ast = sfc.template?.ast as Node | undefined
    if (!ast) continue
    walk(ast, (n) => {
      if (n.type === 2) { // text
        const txt = String(n.content).trim()
        if (/[A-Za-zঀ-৿]{2,}/.test(txt) && !FORMAT_NAMES.has(txt)) found.push(`${f}: text "${txt}"`)
      }
      if (n.type === 1) for (const p of n.props ?? []) {
        if (p.type === 6 && ATTRS.has(p.name) && p.value && /[A-Za-z]{2,}/.test(p.value.content)) found.push(`${f}: <${n.tag} ${p.name}="${p.value.content}">`)
      }
    })
  }
  assert.deepEqual(found, [])
})

// fields whose value comes from the backend (or the store) and may be an internal identifier or an English sentence
const RAW = /(?:\.|\b)(reason(?:_code)?|code|step|result|status|kind|stage|message|error|hint|detail|summary|description|label|boundary_type|gen_status|method|state|ace_task|ace_model|config_hash|msg)\b/
test('no template prints a backend field raw: only through t(), CodeText, TechDetail or labelOf()', () => {
  const found: string[] = []
  // allowed because the value is a closed frontend enum that is translated by a key family tested in videoScoreLocale.test.ts
  for (const { f, sfc } of parsed) {
    const ast = sfc.template?.ast as Node | undefined
    if (!ast) continue
    walk(ast, (n) => {
      if (n.type !== 5) return // interpolation
      const src = String((n as any).content?.content ?? '')
      if (/\bt\(|labelOf\(/.test(src)) return
      if (f.endsWith('/CodeText.vue') || f.endsWith('/TechDetail.vue')) return // these ARE the technical-details disclosure
      if (/GLYPH\[|^\s*(frac|ms)\(/.test(src)) return // glyph tables and number formatters, not backend text
      if (RAW.test(src)) found.push(`${f}: {{ ${src.trim()} }}`)
    })
  }
  assert.deepEqual(found, [])
})

test('script blocks have no hard-coded user-facing sentence', () => {
  const found: string[] = []
  for (const { f, sfc } of parsed) {
    const code = (sfc.scriptSetup?.content ?? '').replace(/\/\/.*$/gm, '').replace(/\/\*[\s\S]*?\*\//g, '')
    for (const m of code.matchAll(/(['"`])((?:(?!\1)[^\\\n]|\\.)*)\1/g)) {
      const s = m[2]
      if (/^scoreStudio\.|^common\.|^\.\.?\//.test(s)) continue
      if (/(^|\s)[a-z-]+:[a-z-\[]/.test(s) || /\b(?:px|py|text|bg|border|rounded|flex|grid|gap|w|h|ms|me|ps|pe|absolute|relative)-/.test(s)) continue // class lists
      // a sentence: at least two words of 3+ letters, one capitalised start, and it is not a key path / code token
      if (/^[A-Z][a-z]+(?: [A-Za-z']{3,}){2,}/.test(s) && !/^[A-Z_]+$/.test(s)) found.push(`${f}: "${s}"`)
    }
  }
  assert.deepEqual(found, [])
})

test('every dynamic scoreStudio key family used with a backend value goes through CodeText / labelOf', () => {
  const found: string[] = []
  for (const { f, sfc } of parsed) {
    const ast = sfc.template?.ast as Node | undefined
    if (!ast) continue
    walk(ast, (n) => {
      if (n.type !== 5) return
      const src = String((n as any).content?.content ?? '')
      // t(`scoreStudio.<family>.${x}`) is only allowed for a closed frontend enum
      for (const m of src.matchAll(/t\(`scoreStudio\.([A-Za-z_.]+)\.\$\{([^}]+)\}/g)) {
        const closed = ['mode', 'role', 'ending', 'snap', 'ladder', 'gen', 'hits.st', 'hits.class', 'corr', 'attest.why', 'import.busy', 'arr.modeNote', 'arr.gen', 'arr.job', 'arr.kind', 'sum.t', 'cmp.ch',
          // closed enums produced by the frontend itself: error keys (errorKey()), capability notes, render kind, cue-sheet hit kinds
          'err', 'cap', 'sum', 'hitKind']
        if (!closed.includes(m[1]) && !/^mode$/.test(m[1])) found.push(`${f}: family ${m[1]} with ${m[2]}`)
      }
    })
  }
  assert.deepEqual(found, [])
})
