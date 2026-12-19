import { describe, expect, it } from 'vitest'
import { nextTick } from 'vue'
import SeedField from '../../src/components/shared/sheet/SeedField.vue'
import { SEED_MAX, checkSeed, seedHasError, firstBadSeedId } from '../../src/components/shared/sheet/seedCheck'
import { mountWith } from './helpers'

describe('D-R8-1 checkSeed', () => {
  it.each([['', null], ['  ', null], ['0', 0], ['42', 42], ['2147483647', 2147483647], ['1e3', 1000]])('%j is usable (%s)', (raw, v) => {
    expect(checkSeed(raw as string)).toEqual({ ok: true, value: v })
  })
  it.each([['2147483648', 'range'], ['3302429781', 'range'], ['-1', 'range'], ['1.5', 'whole'], ['1,5', 'whole'], ['abc', 'number'], ['12abc', 'number']])('%j is refused (%s)', (raw, reason) => {
    expect(checkSeed(raw as string)).toEqual({ ok: false, reason })
  })
})

describe('D-R8-1 SeedField', () => {
  async function type(w: ReturnType<typeof mountWith>, text: string) {
    const input = w.find('input')
    ;(input.element as HTMLInputElement).value = text
    await input.trigger('input')
    await input.trigger('change')
    await nextTick()
    return input
  }

  it('flags 3302429781, keeps what was typed, emits nothing and blocks Create', async () => {
    const w = mountWith(SeedField, { value: 7, label: 'Seed', id: 'seed-t1' })
    const input = await type(w, '3302429781')
    expect(w.emitted('update')).toBeUndefined()
    expect((input.element as HTMLInputElement).value).toBe('3302429781')
    expect(input.attributes('aria-invalid')).toBe('true')
    const msg = w.find('#seed-t1-err')
    expect(msg.exists()).toBe(true)
    expect(msg.attributes('role')).toBe('alert')
    expect(msg.text()).toContain(String(SEED_MAX))
    expect(input.attributes('aria-describedby')).toBe('seed-t1-err')
    expect(seedHasError.value).toBe(true)
    expect(firstBadSeedId()).toBe('seed-t1')
    w.unmount()
    expect(seedHasError.value).toBe(false) // an unmounted field no longer blocks
  })

  it.each(['-3', '2.5', 'abc'])('flags %s too', async (text) => {
    const w = mountWith(SeedField, { value: null, label: 'Seed', id: 'seed-t2' })
    const input = await type(w, text)
    expect(input.attributes('aria-invalid')).toBe('true')
    expect(w.emitted('update')).toBeUndefined()
    w.unmount()
  })

  it('a valid number, the maximum and an emptied field go through unchanged and clear the flag', async () => {
    const w = mountWith(SeedField, { value: null, label: 'Seed', id: 'seed-t3' })
    await type(w, '99999999999')
    expect(seedHasError.value).toBe(true)
    await type(w, '2147483647')
    expect(seedHasError.value).toBe(false)
    expect(w.find('input').attributes('aria-invalid')).toBeUndefined()
    expect(w.emitted('update')?.at(-1)).toEqual([2147483647])
    await type(w, '')
    expect(w.emitted('update')?.at(-1)).toEqual([null])
    w.unmount()
  })

  it('the dice clears an unusable entry', async () => {
    const w = mountWith(SeedField, { value: 5, label: 'Seed', id: 'seed-t4' })
    await type(w, '-9')
    expect(seedHasError.value).toBe(true)
    await w.find('button').trigger('click')
    expect(seedHasError.value).toBe(false)
    expect(w.emitted('update')?.at(-1)).toEqual([null])
    w.unmount()
  })
})
