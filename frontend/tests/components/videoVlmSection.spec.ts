// VID-110: the optional video scene model on the Models page (VideoVlmSection.vue). English and Bengali render, Install
// asks first (size, licence, offline default) and no request fires before the confirm button; Verify and Delete call
// the part's own endpoints. The backend is a fetch stub with the wire shapes of GET /api/engines.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { flushPromises, mount } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import VideoVlmSection from '../../src/views/models/VideoVlmSection.vue'
import { useEnginesStore } from '../../src/stores/engines'
import { i18n } from './helpers'

const ID = 'vlm-qwen3vl-4b'
const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } })
const part = (over: Record<string, unknown> = {}) => ({ id: ID, kind: 'vlm', bytes: 8_887_292_732, required: false, deletable: true, verifiable: true, installed: false, on_disk: 0, download: null, ...over })
const stateOf = (p: Record<string, unknown>, downloading: string | null = null) => ({ engines: { video_vlm: { ready: true, parts: [p], on_disk: 0 } }, downloading })

let calls: { url: string; method: string }[] = []
let reply: (url: string, method: string) => Response = () => json({})

function setup(p: Record<string, unknown>, locale: 'en' | 'bn' = 'en', downloading: string | null = null) {
  const pinia = createPinia()
  setActivePinia(pinia)
  const store = useEnginesStore()
  store.state = stateOf(p, downloading) as never
  const w = mount(VideoVlmSection, { global: { plugins: [i18n(locale), pinia] }, attachTo: document.body })
  return { w, store }
}

beforeEach(() => {
  calls = []
  reply = () => json(stateOf(part()))
  vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
    const method = init?.method ?? 'GET'
    calls.push({ url, method })
    return reply(url, method)
  }))
})
afterEach(() => { vi.unstubAllGlobals(); document.body.innerHTML = '' })

describe('VideoVlmSection', () => {
  it('renders in English with the part, its size and an Install button, and requests nothing on mount', () => {
    const { w } = setup(part())
    expect(w.text()).toContain('Video scene model (optional)')
    expect(w.text()).toContain('Qwen3-VL-4B-Instruct')
    expect(w.text()).toContain('8.9')
    expect(w.find('[data-testid="video-vlm-install"]').exists()).toBe(true)
    expect(w.find('[data-testid="video-vlm-dialog"]').exists()).toBe(false)
    expect(calls).toEqual([])
  })

  it('renders in Bengali, labelled pending native review', () => {
    const { w } = setup(part(), 'bn')
    expect(w.text()).toContain('ভিডিও দৃশ্য মডেল')
    expect(w.find('[data-testid="video-vlm-pending"]').text()).toContain('পর্যালোচনা')
    expect(w.find('[data-testid="video-vlm-install"]').text()).toContain('ইনস্টল')
  })

  it('Install only opens the confirmation (size, licence, offline default); no request before Confirm', async () => {
    const { w } = setup(part())
    await w.find('[data-testid="video-vlm-install"]').trigger('click')
    const d = w.find('[data-testid="video-vlm-dialog"]')
    expect(d.exists()).toBe(true)
    expect(d.text()).toContain('8.9 GB')
    expect(d.text()).toContain('Apache-2.0')
    expect(d.text()).toContain('offline by default')
    expect(d.text()).toContain('only when you press Install')
    expect(calls).toEqual([])
    await w.find('[data-testid="video-vlm-cancel"]').trigger('click')
    await flushPromises()
    expect(w.find('[data-testid="video-vlm-dialog"]').exists()).toBe(false)
    expect(calls).toEqual([])
  })

  it('Confirm calls the part download endpoint exactly once', async () => {
    reply = () => json(stateOf(part({ download: { status: 'running', done: 1e9, total: 8.887e9, error: null } }), ID))
    const { w } = setup(part())
    await w.find('[data-testid="video-vlm-install"]').trigger('click')
    await w.find('[data-testid="video-vlm-confirm"]').trigger('click')
    await flushPromises()
    const posts = calls.filter((c) => c.method === 'POST')
    expect(posts).toEqual([{ url: `/api/engines/parts/${ID}/download`, method: 'POST' }])
    expect(w.find('[data-testid="video-vlm-dialog"]').exists()).toBe(false)
  })

  it('Install is disabled while another download runs', () => {
    const { w } = setup(part(), 'en', 'yue2-main')
    expect(w.find('[data-testid="video-vlm-install"]').attributes('disabled')).toBeDefined()
  })

  it('Verify calls the verify endpoint and shows the result', async () => {
    reply = () => json({ part: ID, ok: true, problems: [], files: 12, bytes: 1, hashed: 2, outdated: [], method: 'sha256', offline: true })
    const { w } = setup(part({ installed: true, on_disk: 8_887_292_732 }))
    await w.find('[data-testid="video-vlm-verify"]').trigger('click')
    await flushPromises()
    expect(calls).toEqual([{ url: `/api/engines/parts/${ID}/verify`, method: 'POST' }])
    expect(w.find('[data-testid="video-vlm-check"]').text()).toContain('12 files')
  })

  it('Delete asks first, then calls DELETE on the part', async () => {
    reply = () => json(stateOf(part()))
    const { w } = setup(part({ installed: true, on_disk: 8_887_292_732 }))
    await w.find('[data-testid="video-vlm-delete"]').trigger('click')
    expect(calls).toEqual([])
    expect(w.find('[data-testid="video-vlm-dialog"]').text()).toContain('8.9 GB')
    await w.find('[data-testid="video-vlm-confirm"]').trigger('click')
    await flushPromises()
    expect(calls[0]).toEqual({ url: `/api/engines/parts/${ID}`, method: 'DELETE' })
  })
})
