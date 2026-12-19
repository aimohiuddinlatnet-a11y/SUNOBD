import { afterEach, describe, expect, it, vi } from 'vitest'
import { flushPromises } from '@vue/test-utils'
import ClaudeConnectionRow from '../../src/views/models/ClaudeConnectionRow.vue'
import { mountWith } from './helpers'

const win = window as unknown as { remiqora?: unknown }
afterEach(() => { delete win.remiqora })

describe('Claude connection row (D-R7-2)', () => {
  it('is not shown without the desktop bridge (a browser)', () => {
    expect(mountWith(ClaudeConnectionRow).find('[data-testid="claude-connection-row"]').exists()).toBe(false)
  })

  it('is a labelled, keyboard-reachable button that calls the one parameterless bridge function', async () => {
    const setupClaude = vi.fn(async (...args: unknown[]) => { void args; return { ok: true } })
    win.remiqora = { setupClaude }
    const w = mountWith(ClaudeConnectionRow)
    const b = w.get('[data-testid="claude-setup-button"]')
    expect(b.element.tagName).toBe('BUTTON')
    expect(b.attributes('type')).toBe('button')
    expect(b.attributes('aria-describedby')).toBe('sys-claude-hint')
    expect(w.get('#sys-claude-hint').text()).toMatch(/confirmation/i)
    expect(b.text()).toMatch(/Claude connection/)
    await b.trigger('click')
    await flushPromises()
    expect(setupClaude).toHaveBeenCalledTimes(1)
    expect(setupClaude.mock.calls[0]).toEqual([]) // no arguments ever go to main
    expect(w.get('[role="status"]').text()).not.toBe('')
  })

  it('says so when the app refuses or is busy, and never throws', async () => {
    win.remiqora = { setupClaude: vi.fn(async () => ({ ok: false, reason: 'busy' })) }
    const w = mountWith(ClaudeConnectionRow)
    await w.get('button').trigger('click'); await flushPromises()
    expect(w.get('[role="status"]').text()).toMatch(/already open/i)
    win.remiqora = { setupClaude: vi.fn(async () => { throw new Error('x') }) }
    const w2 = mountWith(ClaudeConnectionRow)
    await w2.get('button').trigger('click'); await flushPromises()
    expect(w2.get('[role="status"]').text()).toMatch(/did not accept/i)
  })
})
