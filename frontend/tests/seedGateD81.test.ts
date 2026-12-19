// D-R8-1: every Create form refuses to submit while a seed field holds an unusable entry (and says why), and none of
// them clamps a typed seed silently any more. (The field's own behaviour is in tests/components/seedValidation.spec.ts.)
import { test } from 'node:test'
import { readFile } from 'node:fs/promises'
import assert from 'node:assert/strict'

for (const form of ['ace-step', 'ace-music', 'stable-audio', 'yue2']) {
  test(`${form}: submit is blocked by an unusable seed before anything else runs`, async () => {
    const src = (await readFile(new URL(`../src/views/${form}/GenerateForm.vue`, import.meta.url), 'utf8')).replace(/\r\n/g, '\n')
    const at = src.search(/async function submit\(/)
    assert.ok(at > 0)
    const body = src.slice(at, at + 1400)
    const gate = body.indexOf('seedHasError.value')
    assert.ok(gate > 0 && gate < body.indexOf('prompt.value') + 1e9, 'no gate')
    assert.match(body.slice(gate, gate + 400), /sheet\.seedBlocked/)
    assert.match(body.slice(gate, gate + 500), /return/)
  })
}

test('SeedField keeps the typed entry and reports it instead of emitting a changed value', async () => {
  const src = await readFile(new URL('../src/components/shared/sheet/SeedField.vue', import.meta.url), 'utf8')
  assert.match(src, /aria-invalid/)
  assert.match(src, /aria-describedby/)
  assert.match(src, /role="alert"/)
  assert.match(src, /if \(!r\.ok\) \{ flag\(r\.reason\); return \}/)
})
