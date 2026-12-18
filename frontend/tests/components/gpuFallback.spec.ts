// GPU-021: Settings GPU picker + explicit fallback picker (SystemSection.vue). The chosen GPU cannot be its own fallback, the
// fallback is sent explicitly, and a fallback that an engine actually used is shown (never silent).
import { afterEach, describe, expect, it, vi } from 'vitest'
import { flushPromises } from '@vue/test-utils'
import SystemSection from '../../src/views/models/SystemSection.vue'
import { mountWith } from './helpers'

const GPU = { index: '0', name: 'NVIDIA GeForce RTX 5090', uuid: 'GPU-aaaa', compute_cap: '12.0', vram_mib: 32607, driver: '1',
  assessment: { supported: true, message: 'ok', refusal: null, cpu_fallback: false, probe_status: 'ok' } }
function api(report: Record<string, unknown>, calls: { url: string; body?: string }[]) {
  return vi.fn(async (url: string, init?: RequestInit) => {
    calls.push({ url, body: init?.body as string | undefined })
    const json = (o: unknown) => new Response(JSON.stringify(o), { status: 200, headers: { 'Content-Type': 'application/json' } })
    if (url.includes('/api/l23/ui-session')) return json({ header: 'X-L23-UI-Session', secret: 's' })
    if (url.includes('/api/system/gpus')) return json(report)
    if (url.includes('/api/system/gpu-device')) return json({ ok: true, device: 'GPU-aaaa', fallback: '', restart_required: true })
    if (url.includes('/api/system/offline')) return json({ offline: false, blocked_count: 0, recent_blocked: [], allowed: [] })
    if (url.includes('/api/model-packs')) return json({ offline: false, packs: [] })
    return json({})
  })
}
afterEach(() => { vi.unstubAllGlobals(); document.body.innerHTML = '' })

describe('SystemSection GPU fallback', () => {
  it('disables the chosen GPU as fallback, sends the fallback explicitly and shows an active fallback', async () => {
    const calls: { url: string; body?: string }[] = []
    vi.stubGlobal('fetch', api({ detected: true, gpus: [GPU], preference: 'GPU-aaaa', fallback: '', any_supported: true,
      active_fallbacks: { ace_step: { wanted: '7', used: 'GPU-aaaa', reason: 'x' } } }, calls))
    const w = mountWith(SystemSection, { attachTo: document.body })
    await flushPromises()
    const fb = w.get('[data-testid=gpu-fallback]')
    expect(fb.find('option[value="GPU-aaaa"]').attributes('disabled')).toBeDefined()
    expect(w.text()).toContain('ace_step')
    expect(w.text()).toContain('GPU-aaaa')
    await fb.setValue('')
    await flushPromises()
    const put = calls.find((c) => c.url.includes('/api/system/gpu-device'))
    expect(put && JSON.parse(put.body as string)).toEqual({ device: 'GPU-aaaa', fallback: '' })
  })
})
