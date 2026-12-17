// The one place that asks the person for a source-rights attestation. `askSourceRights()` opens the dialog
// (components/shared/SourceRightsDialog.vue, mounted once in App.vue) and resolves with what the person attested, or
// null when they cancelled. Nothing is sent from here; the callers put the answer into request.source_rights (jobs)
// or POST it (api/sourceRights.ts attestTrack) together with the trusted-UI header.
import { reactive } from 'vue'
import { attestation, attestTrack, isRightsRequired } from '../api/sourceRights'
import type { AttestedRights, RightsBasis } from '../api/sourceRights'

export interface RightsAsk {
  /** What the audio is, for the dialog text (a file name or a track title). */
  subject: string
  /** What it is needed for: the i18n key tail under sourceRights.use.* (cover, repaint, reference, continue, stems, download, ...). */
  use: string
  trackId?: number | null
}

interface Pending extends RightsAsk { resolve: (v: AttestedRights | null) => void }

export const rightsDialog = reactive<{ open: boolean; ask: RightsAsk | null; error: string; notice: string }>({ open: false, ask: null, error: '', notice: '' })
let pending: Pending | null = null

export function askSourceRights(ask: RightsAsk): Promise<AttestedRights | null> {
  pending?.resolve(null)
  return new Promise((resolve) => {
    pending = { ...ask, resolve }
    rightsDialog.ask = ask
    rightsDialog.error = ''
    rightsDialog.open = true
  })
}

export function confirmRights(holder: string, basis: RightsBasis): void {
  const p = pending
  pending = null
  rightsDialog.open = false
  p?.resolve(attestation(holder, basis, p.trackId))
}

export function dismissNotice(): void {
  rightsDialog.notice = ''
}

export function cancelRights(): void {
  const p = pending
  pending = null
  rightsDialog.open = false
  p?.resolve(null)
}

/** Thrown when the person closes the dialog: the job is not queued and the form shows this message. */
export class RightsDeclinedError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'RightsDeclinedError'
  }
}

/** Text of the active i18n language, for code outside components (loaded late: the language module touches the document). */
async function tr(key: string): Promise<string> {
  return String((await import('../i18n')).i18n.global.t(key))
}

/**
 * Runs a request about one library track (stems, a download). When the backend refuses it for missing source rights
 * (an uploaded track), the person is asked once, the attestation is recorded (POST /api/l23/source-rights with the
 * trusted-UI header) and the request is repeated. A cancelled dialog throws RightsDeclinedError.
 */
export async function withTrackRights<T>(trackId: number, use: string, subject: string, run: () => Promise<T>): Promise<T> {
  try {
    return await run()
  } catch (err) {
    if (!isRightsRequired(err)) throw err
    const a = await askSourceRights({ subject, use, trackId })
    if (!a) throw new RightsDeclinedError(await tr('sourceRights.declined'))
    await attestTrack(trackId, a.holder, (a.rights_basis ?? 'own_recording') as never)
    return await run()
  }
}

/** Clear text for a refused request; `t` is the i18n function. */
export function rightsErrorText(err: unknown, t: (key: string) => string): string | null {
  return isRightsRequired(err) ? `${t('sourceRights.refused')} ${err.message}` : null
}
