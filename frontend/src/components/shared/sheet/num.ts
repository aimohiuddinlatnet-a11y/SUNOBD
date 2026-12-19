/**
 * Numbers as the inspector shows them: in the interface language's own way (a decimal comma in Russian), with as many
 * decimals as the parameter's step has (a step of 0.1 shows "1,0", not "1"), and read back from either separator.
 */
export function stepDecimals(step: number): number {
  return (String(step).split('.')[1] ?? '').length
}

export function formatNum(v: number, locale: string, decimals = 0): string {
  // a typed value may carry more decimals than the step: those are shown, never rounded away
  const own = (String(v).split('.')[1] ?? '').length
  return new Intl.NumberFormat(locale, { minimumFractionDigits: decimals, maximumFractionDigits: Math.max(decimals, own), useGrouping: false }).format(v)
}

/** D-R9-2: Bengali (০-৯) and Arabic-Indic (٠-٩, ۰-۹) digits typed by a native keyboard read as their ASCII digits. */
export function asciiDigits(raw: string): string {
  return raw.replace(/[\u09E6-\u09EF\u0660-\u0669\u06F0-\u06F9]/g, (c) => String(c.charCodeAt(0) - ([0x09E6, 0x0660, 0x06F0].find((b) => c.charCodeAt(0) >= b && c.charCodeAt(0) < b + 10) as number)))
}

/** A typed number in either notation ("1,5" or "1.5"); null for an empty or unreadable field. */
export function parseNum(raw: string): number | null {
  const s = asciiDigits(raw).trim().replace(/\s/g, '').replace(',', '.').replace('\u2212', '-')
  if (s === '') return null
  const v = Number(s)
  return Number.isFinite(v) ? v : null
}
