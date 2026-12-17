// Class strings shared by the Score Studio components. Tokens only (no colour literals), so both themes follow.
export const FOCUS = 'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-focus'
export const BTN = `inline-flex items-center justify-center gap-1.5 rounded-lg border border-border bg-panel-2 px-3 py-1.5 text-sm text-text hover:bg-hover disabled:cursor-not-allowed disabled:opacity-50 ${FOCUS}`
export const BTN_PRIMARY = `inline-flex items-center justify-center gap-1.5 rounded-lg bg-accent1-strong px-3 py-1.5 text-sm font-medium text-white hover:brightness-110 disabled:cursor-not-allowed disabled:opacity-50 ${FOCUS}`
export const BTN_ICON = `inline-flex h-8 w-8 items-center justify-center rounded-lg text-text-dim hover:bg-hover hover:text-text disabled:opacity-40 ${FOCUS}`
export const FIELD = `w-full rounded-lg border border-border bg-panel-2 px-2.5 py-1.5 text-sm text-text placeholder:text-text-dim ${FOCUS}`
export const CARD = 'rounded-xl border border-border bg-panel p-4'
export const LABEL = 'text-xs font-medium text-text-dim'
