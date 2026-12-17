// The synthesizer panel mounted for real in jsdom (no AudioContext there: the panel must say so and still edit the patch).
import { describe, expect, it } from 'vitest'
import { mount, flushPromises } from '@vue/test-utils'
import { i18n } from './helpers'
import SynthPanel from '../../src/components/editor/SynthPanel.vue'
import { SYNTH_PRESETS } from '../../src/audio/synth/synthPresets'

const mountPanel = () => mount(SynthPanel, { global: { plugins: [i18n('en')] }, attachTo: document.body })

describe('SynthPanel', () => {
  it('lists every preset and reports that audio is unavailable instead of failing silently', async () => {
    const w = mountPanel()
    await flushPromises()
    const opts = w.get('[data-testid=synth-preset]').findAll('option').map((o) => o.text())
    expect(opts).toEqual(SYNTH_PRESETS.map((p) => p.name))
    expect(w.find('[data-testid=synth-failed]').exists()).toBe(true)
    w.unmount()
  })
  it('applies a preset to the controls', async () => {
    const w = mountPanel()
    await w.get('[data-testid=synth-preset]').setValue('Wobble Bass')
    expect((w.get('[data-testid=synth-voices]').element as HTMLInputElement).value).toBe('2')
    expect((w.get('[data-testid=synth-unison-1]').element as HTMLInputElement).value).toBe('3')
    w.unmount()
  })
  it('adds and removes modulation routings and stops at 8', async () => {
    const w = mountPanel()
    await w.get('[data-testid=synth-preset]').setValue('Init Saw')
    const slots = () => w.get('[data-testid=synth-matrix]').findAll('select').length / 2
    expect(slots()).toBe(0)
    for (let i = 0; i < 10; i++) await w.get('[data-testid=synth-add-slot]').trigger('click')
    expect(slots()).toBe(8)
    expect((w.get('[data-testid=synth-add-slot]').element as HTMLButtonElement).disabled).toBe(true)
    await w.get('[data-testid=synth-matrix] button[aria-label="Remove routing"]').trigger('click')
    expect(slots()).toBe(7)
    w.unmount()
  })
  it('Escape inside the panel closes it', async () => {
    const w = mountPanel()
    await w.get('[data-testid=synth-keys] button').trigger('keydown', { key: 'Escape' })
    expect(w.emitted('close')).toBeTruthy()
    w.unmount()
  })
  it('has a 25-key keyboard that tolerates presses without audio', async () => {
    const w = mountPanel()
    const keys = w.get('[data-testid=synth-keys]').findAll('button')
    expect(keys.length).toBe(25)
    await keys[0].trigger('pointerdown'); await keys[0].trigger('pointerup')
    w.unmount()
  })
  it('keys have note names and play from the keyboard (Enter/Space) without reaching the page', async () => {
    const w = mountPanel()
    const keys = w.get('[data-testid=synth-keys]').findAll('button')
    expect(keys[0].attributes('aria-label')).toBe('C3')
    expect(keys[1].attributes('aria-label')).toBe('C#3')
    expect(keys[21].attributes('aria-label')).toBe('A4')
    let page = false
    const spy = () => { page = true }
    document.addEventListener('keydown', spy)
    await keys[9].trigger('keydown', { key: ' ', bubbles: true })
    expect(keys[9].attributes('aria-pressed')).toBe('true')
    await keys[9].trigger('keyup', { key: ' ', bubbles: true })
    expect(keys[9].attributes('aria-pressed')).toBe('false')
    document.removeEventListener('keydown', spy)
    expect(page).toBe(false)
    w.unmount()
  })
})
