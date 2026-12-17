import { defineStore } from 'pinia'
import { ref, computed } from 'vue'
import { THEME_CHROME, THEME_STORAGE_KEY, nextMode, normalizeMode, resolveTheme } from './themeLogic'
import type { ResolvedTheme, ThemeMode } from './themeLogic'

/** Fired on window after the painted theme changed; canvas code listens (or uses useThemeRevision) to redraw. */
export const THEME_EVENT = 'remiqora-theme-change'

function readStored(): ThemeMode {
  try { return normalizeMode(localStorage.getItem(THEME_STORAGE_KEY)) } catch { return 'auto' }
}

/** Puts the theme on <html>: data-theme (the tokens switch on it), color-scheme (native controls, scrollbars) and the browser chrome colour. */
export function applyTheme(theme: ResolvedTheme): void {
  const root = document.documentElement
  root.dataset.theme = theme
  root.style.colorScheme = theme
  document.querySelector('meta[name="theme-color"]')?.setAttribute('content', THEME_CHROME[theme])
}

export const useThemeStore = defineStore('theme', () => {
  const mode = ref<ThemeMode>(readStored())
  const mq = typeof window !== 'undefined' && window.matchMedia ? window.matchMedia('(prefers-color-scheme: light)') : null
  const systemLight = ref(mq?.matches ?? false)
  const resolved = computed<ResolvedTheme>(() => resolveTheme(mode.value, systemLight.value))
  /** Bumped on every repaint of the theme; canvases watch it. */
  const revision = ref(0)
  let started = false

  function paint() {
    applyTheme(resolved.value)
    revision.value++
    window.dispatchEvent(new Event(THEME_EVENT))
  }

  function setMode(next: ThemeMode) {
    mode.value = normalizeMode(next)
    try { localStorage.setItem(THEME_STORAGE_KEY, mode.value) } catch { /* private mode: the choice lasts for this visit */ }
    paint()
  }
  function cycle() { setMode(nextMode(mode.value)) }

  /** Called once at start: paints, then follows the system while the mode is Auto. */
  function init() {
    if (started) return
    started = true
    paint()
    mq?.addEventListener?.('change', (e) => {
      systemLight.value = e.matches
      if (mode.value === 'auto') paint()
    })
    window.addEventListener('storage', (e) => {
      if (e.key !== THEME_STORAGE_KEY) return
      mode.value = normalizeMode(e.newValue)
      paint()
    })
  }

  return { mode, resolved, revision, setMode, cycle, init }
})
