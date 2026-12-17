// Every interface language must use keys that English has: a key English does not have is never shown, and a
// translation that drifts from the English keys would silently miss its place. Bengali is a partial draft, so it
// may lack keys (they fall back to English) but must not add any.
//
// Known gap (pre-existing, not from this change): the 19 older locales all carry the same 235 keys that en.ts lacks
// (tests/fixtures/locale-known-en-gap.json). Those are allowed here so that NEW drift fails the test. Each entry must
// be resolved by adding the key to en.ts (and then removing it from the fixture) or by pruning it from the locale.
import { test } from 'node:test'
import { register } from 'node:module'
import { readFile } from 'node:fs/promises'
import assert from 'node:assert/strict'

// The locale files import their parts without an extension ('./ar/part1'), which Node does not resolve for .ts
// files on its own. This hook adds '.ts' (or '/index.ts') to relative imports that fail to resolve.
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

type Messages = Record<string, unknown>

/** The dotted paths of every string (or list) in a message tree. */
function keysOf(messages: Messages, prefix = ''): string[] {
  return Object.entries(messages).flatMap(([key, value]) => {
    const path = prefix ? `${prefix}.${key}` : key
    return value !== null && typeof value === 'object' && !Array.isArray(value)
      ? keysOf(value as Messages, path)
      : [path]
  })
}

const knownGap = new Set<string>(JSON.parse(await readFile(new URL('./fixtures/locale-known-en-gap.json', import.meta.url), 'utf8')))
const indexSource = await readFile(new URL('../src/i18n/index.ts', import.meta.url), 'utf8')
const codes = [...indexSource.matchAll(/\{ code: '([^']+)'/g)].map((m) => m[1])

async function loadLocale(code: string): Promise<Messages> {
  const mod = await import(`../src/locales/${code}.ts`)
  return mod.default as Messages
}

const en = await loadLocale('en')
const enKeys = new Set(keysOf(en))

test('the language list in src/i18n is parsed (every language has a locale file)', () => {
  assert.ok(codes.includes('en') && codes.includes('ru') && codes.includes('bn'), `codes: ${codes.join(', ')}`)
  assert.equal(new Set(codes).size, codes.length, 'a language code is listed twice')
})

for (const code of codes.filter((c) => c !== 'en')) {
  test(`locale ${code} has no key that English does not have`, async () => {
    const extra = keysOf(await loadLocale(code)).filter((k) => !enKeys.has(k) && !knownGap.has(k))
    assert.deepEqual(extra, [], `${code} has keys missing from en: ${extra.slice(0, 20).join(', ')}`)
  })
}

test('bn (Bengali) has no key missing from en', async () => {
  const bn = keysOf(await loadLocale('bn'))
  assert.ok(bn.length > 0, 'bn has no keys')
  assert.deepEqual(bn.filter((k) => !enKeys.has(k)), [])
})
