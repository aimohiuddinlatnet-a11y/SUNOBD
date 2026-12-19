// Score Studio preview panel (VID-066..068 UI side), export encoder line (VID-111), code-label fallback namespace.
// jsdom has no AudioContext or media playback: the render job and the player are not run here (that is the Playwright
// run against the live backend, qa/evidence/5090/audit/batchW_wp5). This pins the states, the labels and the locale keys.
import { describe, expect, it } from 'vitest'
import PreviewPanel from '../../src/components/score/studio/PreviewPanel.vue'
import ExportPanel from '../../src/components/score/studio/ExportPanel.vue'
import CodeText from '../../src/components/score/studio/CodeText.vue'
import en from '../../src/locales/en'
import bn from '../../src/locales/bn'
import { mountWith } from './helpers'

const base = { projectId: 'p1', video: null, dialogue: [], durationUs: 30_000_000, hasTakes: true, busy: false }

describe('PreviewPanel', () => {
  it('shows the render button, a disabled play button and the dialogue toggle before any render', () => {
    const w = mountWith(PreviewPanel, base)
    expect(w.get('[data-testid="preview-render"]').attributes('disabled')).toBeUndefined()
    expect(w.get('[data-testid="preview-play"]').attributes('disabled')).toBeDefined()
    expect(w.get('[data-testid="preview-dialogue"]').attributes('type')).toBe('checkbox')
    expect(w.attributes('data-state')).toBe('idle')
    expect(w.text()).toContain('Preview with video')
  })
  it('cannot render without takes and says why', () => {
    const w = mountWith(PreviewPanel, { ...base, hasTakes: false })
    expect(w.get('[data-testid="preview-render"]').attributes('disabled')).toBeDefined()
    expect(w.text()).toMatch(/Generate or choose takes first/)
  })
  it('is labelled in Bengali too (machine-written, pending native review)', () => {
    const w = mountWith(PreviewPanel, base, 'bn')
    expect(w.text()).toContain('ভিডিওসহ প্রিভিউ')
  })
})

describe('ExportPanel encoder line and MP3 message', () => {
  const caps = (mp3: boolean) => ({ ace_available: true, encoders: { wav: true, flac: true, mp3 }, raw: { ffmpeg: { license: 'lgpl', formats: { wav: { available: true, encoder: 'pcm_s24le' }, flac: { available: true, encoder: 'flac' }, mp3: { available: mp3, encoder: mp3 ? 'libmp3lame' : '' } } } } })
  const props = (mp3: boolean) => ({ capabilities: caps(mp3), exportState: { jobId: null, status: 'idle', artifactIds: [], error: null }, busy: false, ready: true, hasTakes: true })
  it('lists the encoders the backend reported and the build licence', () => {
    const w = mountWith(ExportPanel, props(true))
    expect(w.get('[data-testid="export-encoders"]').text()).toBe('Encoders found: WAV (pcm_s24le), FLAC (flac), MP3 (libmp3lame). FFmpeg build licence: LGPL.')
    expect(w.find('[data-testid="export-mp3-off"]').exists()).toBe(false)
  })
  it('a missing MP3 encoder disables MP3 and says so', () => {
    const w = mountWith(ExportPanel, props(false))
    expect(w.get('[data-testid="export-mp3-off"]').text()).toMatch(/MP3 is switched off/)
    expect(w.get('[data-testid="export-encoders"]').text()).not.toMatch(/MP3/)
    const mp3 = w.findAll('input[type=checkbox]').find((i) => i.element.closest('label')?.textContent?.trim().startsWith('MP3'))!
    expect(mp3.attributes('disabled')).toBeDefined()
  })
})

describe('CodeText falls back to the scoreStudio2 label namespace', () => {
  it('STRETCH_CAP and DISPLACED have a plain sentence instead of the "unrecognised value" text', () => {
    for (const code of ['STRETCH_CAP', 'DISPLACED']) {
      const w = mountWith(CodeText, { family: 'reason', code })
      expect(w.find('[data-unknown-code]').exists()).toBe(false)
      expect(w.text()).not.toMatch(/unrecognised/i)
      expect(w.text().length).toBeGreaterThan(20)
    }
  })
  it('a truly unknown code still shows the generic sentence', () => {
    expect(mountWith(CodeText, { family: 'reason', code: 'NOPE_NOT_A_CODE' }).find('[data-unknown-code]').exists()).toBe(true)
  })
})

describe('scoreStudio2 locale parity', () => {
  const keys = (o: unknown, p = ''): string[] => (typeof o === 'string' ? [p] : Object.entries(o as Record<string, unknown>).flatMap(([k, v]) => keys(v, p ? `${p}.${k}` : k)))
  it('every English scoreStudio2 key has a Bengali string', () => {
    const e = keys((en as Record<string, unknown>).scoreStudio2, 'scoreStudio2')
    const b = new Set(keys((bn as Record<string, unknown>).scoreStudio2, 'scoreStudio2'))
    expect(e.length).toBeGreaterThan(20)
    expect(e.filter((k) => !b.has(k))).toEqual([])
  })
})
