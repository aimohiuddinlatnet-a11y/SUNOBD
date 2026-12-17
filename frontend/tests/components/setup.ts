// jsdom lacks a few browser APIs the Score Studio components touch.
import { afterEach } from 'vitest'
import { cleanup } from '@vue/test-utils'

Object.defineProperty(HTMLMediaElement.prototype, 'play', { configurable: true, value: () => Promise.resolve() })
Object.defineProperty(HTMLMediaElement.prototype, 'pause', { configurable: true, value: () => undefined })
Object.defineProperty(HTMLElement.prototype, 'setPointerCapture', { configurable: true, value: () => undefined })
afterEach(() => { document.body.innerHTML = ''; cleanup?.() })
// jsdom has no layout: report every attached element as rendered so the dialog focus trap can find its focusable controls.
Object.defineProperty(HTMLElement.prototype, 'offsetParent', { configurable: true, get() { return (this as HTMLElement).parentNode } })
