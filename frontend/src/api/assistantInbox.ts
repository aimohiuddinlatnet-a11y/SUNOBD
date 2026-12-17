// The editor assistant's inbox (backend/app/assistant_inbox.py): plans queued by the user's own Claude client over MCP.
// The editor polls it only while the user has switched "Accept plans from my Claude client" on; it never applies anything
// from here: a plan is shown with the usual preview and applied only by the Confirm button.
import { apiFetch, apiJson } from './http'

const BASE = '/api/editor-assistant'

export interface InboxPlan {
  id: string
  client_plan_id: string
  state: string
  summary: string
  operation_count: number
  ops: unknown
  ops_hash: string
  base_revision: string | null
  expires_at: number
}
export interface EditorContext {
  clip_count: number
  revision: string
  share_outline: boolean
  bpm: number
  lanes: { id: string; name: string; clips: { id: string; label: string; start: number; end: number }[] }[]
  buses: { id: string; name: string }[]
}
export type Resolution = 'applied' | 'rejected' | 'cancelled' | 'stale' | 'invalid' | 'expired'

export const putContext = (c: EditorContext) => apiJson<{ ok: boolean }>(`${BASE}/context`, c, 'PUT')
export const putListening = (accepting: boolean) => apiJson<{ ok: boolean }>(`${BASE}/listening`, { accepting }, 'PUT')
export const getInbox = () => apiFetch<{ plans: InboxPlan[] }>(`${BASE}/inbox`)
export const resolvePlan = (id: string, state: Resolution, reason = '') => apiJson<{ state: string }>(`${BASE}/plans/${encodeURIComponent(id)}/resolve`, { state, reason })
