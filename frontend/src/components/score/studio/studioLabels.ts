// Translated label for a backend code, usable inside a t() parameter. An unknown code gives the generic translated sentence,
// never the raw identifier (templates show the raw code only inside a technical-details disclosure: CodeText / TechDetail).
import { useI18n } from 'vue-i18n'

export function useLabels() {
  const { t, te } = useI18n()
  function labelOf(family: string, code: string | number | null | undefined): string {
    if (code === null || code === undefined || code === '') return '-'
    const key = `scoreStudio.${family}.${String(code)}`
    if (te(key) || te(key, 'en')) return t(key)
    const more = `scoreStudio2.${family}.${String(code)}` // labels added after the first Score Studio locale (scoreStudio2.en.ts)
    return te(more) || te(more, 'en') ? t(more) : t('scoreStudio.unknownCode')
  }
  return { labelOf }
}
