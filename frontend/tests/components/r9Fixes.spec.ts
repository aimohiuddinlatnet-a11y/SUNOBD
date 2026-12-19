// Round 9 low-severity fixes: D-R9-1 About release label, D-R9-2 Bengali digit seeds, D-R9-3 header stacking, D-R9-6 MCP outcomes.
import { afterEach, describe, expect, it, vi } from 'vitest'
import { flushPromises } from '@vue/test-utils'
import { nextTick } from 'vue'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'

const about = vi.hoisted(() => ({ value: { app: 'L23 Music Studio', version: '0.9.0', release_label: 'v0.9.0 Beta' } as { app: string; version: string | null; release_label: string | null } | Error }))
vi.mock('../../src/api/system', async (orig) => ({
  ...(await orig<typeof import('../../src/api/system')>()),
  getAbout: vi.fn(async () => { if (about.value instanceof Error) throw about.value; return about.value }),
  getGpuProbe: vi.fn(async () => ({ status: 'not_probed' })),
}))
import AboutDialog from '../../src/components/shared/AboutDialog.vue'
import SeedField from '../../src/components/shared/sheet/SeedField.vue'
import ClaudeConnectionRow from '../../src/views/models/ClaudeConnectionRow.vue'
import { checkSeed } from '../../src/components/shared/sheet/seedCheck'
import { asciiDigits, formatNum } from '../../src/components/shared/sheet/num'
import { mountWith } from './helpers'

const win = window as unknown as { remiqora?: unknown }
afterEach(() => { delete win.remiqora; document.body.innerHTML = '' })

describe('D-R9-1 About shows the release label', () => {
  it('shows "v0.9.0 Beta" from /api/system/about', async () => {
    about.value = { app: 'L23 Music Studio', version: '0.9.0', release_label: 'v0.9.0 Beta' }
    mountWith(AboutDialog, { open: true }); await flushPromises()
    expect(document.body.querySelector('[data-testid="about-version"]')?.textContent).toBe('v0.9.0 Beta')
  })
  it.each([[null], [new Error('offline')]])('falls back to the plain version (%s)', async (v) => {
    about.value = v === null ? { app: 'L23 Music Studio', version: null, release_label: null } : (v as Error)
    mountWith(AboutDialog, { open: true }); await flushPromises()
    const t = document.body.querySelector('[data-testid="about-version"]')?.textContent ?? ''
    expect(t).toMatch(/^Version \d+\.\d+\.\d+/)
    expect(t).not.toMatch(/Beta/)
  })
})

describe('D-R9-2 Bengali and Arabic-Indic digits', () => {
  it('asciiDigits maps every script digit and leaves the rest', () => {
    expect(asciiDigits('০১২৩৪৫৬৭৮৯')).toBe('0123456789')
    expect(asciiDigits('٠١٢٣٤٥٦٧٨٩')).toBe('0123456789')
    expect(asciiDigits('۰۱۲۳۴۵۶۷۸۹')).toBe('0123456789')
    expect(asciiDigits('12ab-3')).toBe('12ab-3')
  })
  it('checkSeed accepts them and still refuses out of range / fractions / junk', () => {
    expect(checkSeed('১২৩৪৫')).toEqual({ ok: true, value: 12345 })
    expect(checkSeed('২১৪৭৪৮৩৬৪৭')).toEqual({ ok: true, value: 2147483647 })
    expect(checkSeed('২১৪৭৪৮৩৬৪৮')).toEqual({ ok: false, reason: 'range' })
    expect(checkSeed('১.৫')).toEqual({ ok: false, reason: 'whole' })
    expect(checkSeed('অ১')).toEqual({ ok: false, reason: 'number' })
    expect(checkSeed('42')).toEqual({ ok: true, value: 42 })
  })
  it('the Bengali field shows Bengali digits and accepts them typed back, emitting an ASCII-valued number', async () => {
    const w = mountWith(SeedField, { value: 98765, label: 'Seed', id: 'seed-r9' }, 'bn')
    const input = w.find('input')
    expect((input.element as HTMLInputElement).value).toBe(formatNum(98765, 'bn'))
    ;(input.element as HTMLInputElement).value = '১২৩৪৫'
    await input.trigger('input'); await input.trigger('change'); await nextTick()
    expect(input.attributes('aria-invalid')).toBeUndefined()
    expect(w.emitted('update')).toEqual([[12345]])
    w.unmount()
  })
})

describe('D-R9-3 the header stays above the form drawer while its language menu is open', () => {
  it('the menu marks itself and the header lifts above the drawers (z-50) only then', () => {
    const lang = readFileSync(join(process.cwd(), 'src/components/shared/HeaderLanguage.vue'), 'utf8')
    const hdr = readFileSync(join(process.cwd(), 'src/components/shared/AppHeader.vue'), 'utf8')
    expect(lang).toMatch(/data-header-menu/)
    expect(hdr).toMatch(/z-40 has-\[\[data-header-menu\]\]:z-\[60\]/)
  })
})

describe('D-R9-6 MCP setup says what happened', () => {
  async function say(outcome: string | undefined, locale: 'en' | 'bn' = 'en') {
    win.remiqora = { setupClaude: vi.fn(async () => ({ ok: true, outcome })) }
    const w = mountWith(ClaudeConnectionRow, {}, locale)
    await w.get('button').trigger('click'); await flushPromises()
    return w.get('[role="status"]').text()
  }
  it('offline refusal, cancel, failure and success read differently', async () => {
    const m = { offline: await say('offline'), cancelled: await say('cancelled'), failed: await say('failed'), done: await say('done') }
    expect(m.offline).toMatch(/Refused.*Offline mode/)
    expect(m.cancelled).toMatch(/Cancelled/)
    expect(m.failed).toMatch(/failed/)
    expect(m.done).toMatch(/finished/)
    expect(new Set(Object.values(m)).size).toBe(4)
  })
  it('an older desktop without an outcome keeps the generic text', async () => {
    expect(await say(undefined)).toMatch(/finished or was cancelled/)
  })
  it('has Bengali for each outcome', async () => {
    const t = [await say('offline', 'bn'), await say('cancelled', 'bn'), await say('failed', 'bn'), await say('done', 'bn')]
    for (const s of t) expect(s).toMatch(/[ঀ-৿]/)
    expect(new Set(t).size).toBe(4)
  })
})
