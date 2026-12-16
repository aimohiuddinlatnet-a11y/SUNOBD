import { onBeforeUnmount, onMounted, ref } from 'vue'
import { THEME_EVENT } from './themeStore'

/** A CSS custom property of <html> as a string (colours for canvas code); the fallback is used before styles load or in tests. */
export function cssVar(name: string, fallback: string): string {
  if (typeof document === 'undefined') return fallback
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim()
  return v || fallback
}

/** True while the light theme is painted (canvas code that picks between two stored palettes). */
export function isLightTheme(): boolean {
  return typeof document !== 'undefined' && document.documentElement.dataset.theme === 'light'
}

/** Reads many tokens at once: { key: '--css-var' } plus fallbacks (dark values) in `fallbacks`. */
export function readTokens<T extends Record<string, string>>(map: T, fallbacks: Record<keyof T, string>): Record<keyof T, string> {
  const out = {} as Record<keyof T, string>
  for (const k in map) out[k] = cssVar(map[k], fallbacks[k])
  return out
}

/** A number that goes up whenever the theme is repainted: add it to a canvas's watch list to redraw. */
export function useThemeRevision() {
  const rev = ref(0)
  const on = () => { rev.value++ }
  onMounted(() => window.addEventListener(THEME_EVENT, on))
  onBeforeUnmount(() => window.removeEventListener(THEME_EVENT, on))
  return rev
}
