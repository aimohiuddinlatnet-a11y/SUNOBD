// Overflow-risk regression (qa/i18n_bn/REVIEW_NOTES.md, 4 HIGH items): the Bengali strings that sit in nowrap rows, menu
// buttons and selects stay short (<= 1.3x the English length, hard cap 24 chars) and keep their placeholders. The machine
// strings stay labelled pending native review; nothing here claims native approval.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { register } from 'node:module'
const resolveHook = `
export async function resolve(specifier, context, next) {
  try {
    return await next(specifier, context);
  } catch (err) {
    if (err.code !== 'ERR_MODULE_NOT_FOUND' || !/^\\.\\.?\\//.test(specifier)) throw err;
    try { return await next(specifier + '.ts', context); } catch { return next(specifier + '/index.ts', context); }
  }
}`
register('data:text/javascript,' + encodeURIComponent(resolveHook))
const en = (await import('../src/locales/en.ts')).default
const bn = (await import('../src/locales/bn.ts')).default

type M = Record<string, unknown>
const at = (m: M, p: string): string => p.split('.').reduce<unknown>((o, k) => (o as M)?.[k], m) as string
const HIGH: Array<[string, string, M, M]> = [
  ['sheet.styleKept', 'sheet.styleKept', en as M, bn as M],
  ['clipTools.repeat', 'clipTools.repeat', en as M, bn as M],
  ['collectionOrder.export', 'collectionOrder.export', en as M, bn as M],
]

test('the HIGH overflow strings are short and keep their placeholders', () => {
  for (const [key, , e, b] of HIGH) {
    const ev = at(e, key), bv = at(b, key)
    assert.equal(typeof bv, 'string', key)
    assert.ok([...bv].length <= 24, `${key}: ${[...bv].length} chars`)
    assert.ok([...bv].length <= Math.max(24, [...ev].length * 1.3), key)
    assert.deepEqual(bv.match(/\{\w+\}/g) ?? [], ev.match(/\{\w+\}/g) ?? [], key)
  }
})

test('sourceRights licensed option is short in bn', () => {
  const v = at(bn as M, 'sourceRights.bases.licensed')
  assert.ok([...v].length <= 24, v)
})

test('the export button carries a title tooltip with the full text, and the nowrap span truncates', () => {
  const co = readFileSync(new URL('../src/components/library/CollectionOrder.vue', import.meta.url), 'utf8')
  assert.match(co, /data-testid="album-export"[^>]*download/)
  assert.match(co, /:title="t\('collectionOrder\.exportHint'\)"/)
  assert.match(co, /truncate[^"]*"[^>]*:title="t\('collectionOrder\.exportHint'\)"/)
  assert.ok(at(en as M, 'collectionOrder.exportHint'))
  assert.ok(at(bn as M, 'collectionOrder.exportHint'))
  const gf = readFileSync(new URL('../src/views/ace-music/GenerateForm.vue', import.meta.url), 'utf8')
  assert.match(gf, /truncate whitespace-nowrap[^>]*:title="t\('sheet\.styleKept'\)"/)
})

test('the new Bengali parts say pending native review', () => {
  for (const f of ['bn.overflow.ts', 'studioPanels.bn.ts']) {
    assert.match(readFileSync(new URL('../src/locales/' + f, import.meta.url), 'utf8'), /PENDING NATIVE REVIEW/)
  }
})
