// Data safety (U7): locale parity (Bengali draft adds no key English lacks) and the admin-token helpers.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import en from '../src/locales/dataSafety.en.ts'
import bn from '../src/locales/dataSafety.bn.ts'

type Tree = { [k: string]: Tree | string }
const flat = (o: Tree, p = ''): string[] => Object.entries(o).flatMap(([k, v]) => (typeof v === 'string' ? [p + k] : flat(v, `${p}${k}.`)))

test('Bengali data-safety draft carries no key English lacks', () => {
  const enKeys = new Set(flat(en as Tree))
  for (const k of flat(bn as Tree)) assert.ok(enKeys.has(k), `bn adds ${k}`)
})

test('every history source and role the page shows has an English string', () => {
  const e = en as unknown as { dataSafety: { history: { source: Record<string, string> }; perms: { role: Record<string, string> } } }
  for (const s of ['create', 'save', 'autosave', 'restore']) assert.equal(typeof e.dataSafety.history.source[s], 'string')
  for (const r of ['open', 'standard', 'admin']) assert.equal(typeof e.dataSafety.perms.role[r], 'string')
})

test('lineage relations the backend can send all have a label', () => {
  const rel = (en as unknown as { libraryMeta: { relation: Record<string, string> } }).libraryMeta.relation
  for (const r of ['continue', 'cover', 'retake', 'remix']) assert.equal(typeof rel[r], 'string')
})
