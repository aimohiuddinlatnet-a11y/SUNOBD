/** Pure theme logic (no DOM, no Vue): the stored mode, the system preference and the theme that follows from them. */

export type ThemeMode = 'auto' | 'dark' | 'light'
export type ResolvedTheme = 'dark' | 'light'

export const THEME_STORAGE_KEY = 'remiqora.theme'
export const THEME_MODES: readonly ThemeMode[] = ['auto', 'dark', 'light']
/** Dark is the default: no stored choice (or a damaged one) means Auto, and with no system preference, dark. */
export const DEFAULT_MODE: ThemeMode = 'auto'

/** A stored value read safely: anything but the three known modes falls back to the default. */
export function normalizeMode(raw: unknown): ThemeMode {
  return raw === 'auto' || raw === 'dark' || raw === 'light' ? raw : DEFAULT_MODE
}

/** The theme to paint. `systemLight` is the result of matchMedia('(prefers-color-scheme: light)'); unknown means dark. */
export function resolveTheme(mode: ThemeMode, systemLight: boolean | null | undefined): ResolvedTheme {
  if (mode === 'dark') return 'dark'
  if (mode === 'light') return 'light'
  return systemLight === true ? 'light' : 'dark'
}

/** The next mode when the header button is pressed: Auto, Dark, Light, Auto... */
export function nextMode(mode: ThemeMode): ThemeMode {
  return THEME_MODES[(THEME_MODES.indexOf(mode) + 1) % THEME_MODES.length]
}

/** The page's browser chrome colour (meta theme-color) for a theme: the page background. */
export const THEME_CHROME: Record<ResolvedTheme, string> = { dark: '#0f0f14', light: '#f5f5f7' }
