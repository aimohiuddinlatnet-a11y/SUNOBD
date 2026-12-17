// First-run storage step (FirstRunStorageDialog.vue): silent in the browser and when the choice is no longer editable;
// accepting the defaults or picking folders goes through the desktop bridge, and a refusal stays on screen.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { flushPromises } from '@vue/test-utils'
import FirstRunStorageDialog from '../../src/components/shared/FirstRunStorageDialog.vue'
import { mountWith } from './helpers'

type Bridge = {
  get: ReturnType<typeof vi.fn>
  choose: ReturnType<typeof vi.fn>
  set: ReturnType<typeof vi.fn>
}
function bridgeWith(editable: boolean, setResult: unknown = { ok: true, locations: {} }): Bridge {
  return {
    get: vi.fn(async () => ({ roles: [], locations: { temp: 'E:\\tmp' }, file: 'x', editable })),
    choose: vi.fn(async () => 'D:\\L23\\picked'),
    set: vi.fn(async () => setResult),
  }
}
const setBridge = (b: Bridge | undefined) => {
  ;(window as unknown as { remiqora?: unknown }).remiqora = b ? { storage: b } : undefined
}
const dialog = () => document.body.querySelector<HTMLElement>('[role="dialog"]')
const buttonText = (text: string) => [...document.body.querySelectorAll('button')].find((b) => b.textContent?.trim() === text) as HTMLButtonElement | undefined

beforeEach(() => { setBridge(undefined) })
afterEach(() => { setBridge(undefined); vi.unstubAllGlobals(); document.body.innerHTML = '' })

describe('FirstRunStorageDialog', () => {
  it('shows nothing in the browser (no bridge) and makes no request', async () => {
    const fetchSpy = vi.fn()
    vi.stubGlobal('fetch', fetchSpy)
    mountWith(FirstRunStorageDialog)
    await flushPromises()
    expect(dialog()).toBeNull()
    expect(fetchSpy).not.toHaveBeenCalled()
  })

  it('shows nothing once the choice is no longer editable', async () => {
    setBridge(bridgeWith(false))
    mountWith(FirstRunStorageDialog)
    await flushPromises()
    expect(dialog()).toBeNull()
  })

  it('accepting the defaults saves with no picks and closes the step', async () => {
    const b = bridgeWith(true)
    setBridge(b)
    mountWith(FirstRunStorageDialog)
    await flushPromises()
    expect(dialog()).not.toBeNull()
    expect(dialog()!.getAttribute('aria-labelledby')).toBe('first-run-storage-title')
    expect(document.body.textContent).toContain('Where should L23 keep its data?')
    buttonText('Use the default folders')!.click()
    await flushPromises()
    expect(b.set).toHaveBeenCalledWith({})
    expect(dialog()).toBeNull()
  })

  it('a picked folder is saved for its role; a refusal stays on screen in words', async () => {
    const b = bridgeWith(true, { ok: false, errors: { ai_models: 'not_writable' } })
    setBridge(b)
    mountWith(FirstRunStorageDialog)
    await flushPromises()
    document.body.querySelector<HTMLButtonElement>('button[aria-label="Choose: AI models"]')!.click()
    await flushPromises()
    expect(b.choose).toHaveBeenCalled()
    buttonText('Continue with these folders')!.click()
    await flushPromises()
    expect(b.set).toHaveBeenCalledWith({ ai_models: 'D:\\L23\\picked' })
    expect(dialog()).not.toBeNull()
    const alert = document.body.querySelector('[role="alert"]')!
    expect(alert.textContent).toContain('The app cannot write to this folder')
    expect(alert.textContent).not.toContain('not_writable')
  })

  it('a folder chosen and then given back to the default is sent as null', async () => {
    const b = bridgeWith(true)
    setBridge(b)
    mountWith(FirstRunStorageDialog)
    await flushPromises()
    document.body.querySelector<HTMLButtonElement>('button[aria-label="Choose: Temporary files"]')!.click()
    await flushPromises()
    document.body.querySelector<HTMLButtonElement>('button[aria-label="Default: Temporary files"]')!.click()
    await flushPromises()
    buttonText('Continue with these folders')!.click()
    await flushPromises()
    expect(b.set).toHaveBeenCalledWith({ temp: null })
  })
})
