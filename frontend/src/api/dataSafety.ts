// Data safety: project history / autosave, backups, archives, diagnostics, local admin PIN + audit viewer, playlist
// order, track revisions and lineage (backend: routes_library_ext.py, routes_local_perms.py).
import { apiFetch, apiJson } from './http'

export interface Revision { id: number; project_id: number; created_at: string; source: string; name: string; sha256: string; size?: number }
export interface BackupItem { id: string; size: number; created_at?: string; label?: string; counts?: Record<string, number>; damaged?: boolean }
export interface BackupSettings { interval_hours: number; keep: number; last_auto: string | null }
export interface PermissionsState { role: 'open' | 'standard' | 'admin'; pin_set: boolean; admin_actions: { id: string; what: string }[] }
export interface AuditItem { id: number; ts: string; actor: string; action: string; subject: string; details: Record<string, unknown> }
export interface ImportReport { kind: string; tracks: number; signature_valid: boolean; rights_restored: boolean; dry_run: boolean; project_id?: number; collection_id?: number; track_ids?: number[] }
export interface TrackRevision { id: number; created_at: string; title: string; description: string; tags: string[] }
export interface LineageGraph {
  track_id: number
  nodes: { id: number; title: string; model: string; created_at: string; role: 'self' | 'ancestor' | 'descendant'; missing?: boolean; in_trash?: boolean }[]
  edges: { from: number; to: number; relation: string }[]
  stems: string[]
  midi: string[]
}
export interface PreflightReport { ok: boolean; engine: string; problems: { kind: string; message: string }[]; have: Record<string, number | null> }

const TOKEN_KEY = 'remiqora_admin_token'
export const adminToken = (): string => { try { return sessionStorage.getItem(TOKEN_KEY) ?? '' } catch { return '' } }
export const setAdminToken = (t: string): void => { try { t ? sessionStorage.setItem(TOKEN_KEY, t) : sessionStorage.removeItem(TOKEN_KEY) } catch { /* blocked */ } }
const H = (): Record<string, string> => (adminToken() ? { 'X-L23-Admin-Token': adminToken() } : {})
const send = <T>(url: string, body: unknown, method = 'POST'): Promise<T> =>
  apiFetch<T>(url, { method, headers: { 'Content-Type': 'application/json', ...H() }, body: JSON.stringify(body) })

// project history / autosave
export const listRevisions = async (id: number): Promise<Revision[]> => (await apiFetch<{ data: Revision[] }>(`/api/projects/${id}/revisions`)).data
export const restoreRevision = (id: number, rev: number) => apiFetch<{ id: number; name: string }>(`/api/projects/${id}/revisions/${rev}/restore`, { method: 'POST' })
export const autosaveProject = (id: number, name: string, data: unknown) => apiJson<{ saved: boolean }>(`/api/projects/${id}/autosave`, { name, data })
export const latestAutosave = async (id: number) =>
  (await apiFetch<{ autosave: (Revision & { data: unknown }) | null }>(`/api/projects/${id}/autosave`)).autosave

// backups
export const listBackups = () => apiFetch<{ data: BackupItem[]; settings: BackupSettings }>('/api/backups')
export const createBackup = () => apiJson<BackupItem>('/api/backups', { label: 'manual' })
export const verifyBackup = (id: string) => apiFetch<{ ok: boolean; counts: Record<string, number> }>(`/api/backups/${encodeURIComponent(id)}/verify`, { method: 'POST' })
export const restoreBackup = (id: string, dryRun: boolean) =>
  send<{ dry_run: boolean; backup_counts: Record<string, number>; live_counts: Record<string, number>; safety_backup?: string; audio_missing_at_backup: number }>(
    `/api/backups/${encodeURIComponent(id)}/restore`, { dry_run: dryRun })
export const deleteBackup = (id: string) => apiFetch(`/api/backups/${encodeURIComponent(id)}`, { method: 'DELETE', headers: H() })
export const setBackupSchedule = (interval_hours: number, keep: number) => apiJson<BackupSettings>('/api/backups/settings', { interval_hours, keep }, 'PUT')

// archives
export async function importArchive(file: File, dryRun = false): Promise<ImportReport> {
  const form = new FormData()
  form.append('archive', file)
  return apiFetch<ImportReport>(`/api/library/import${dryRun ? '?dry_run=true' : ''}`, { method: 'POST', body: form })
}
export const projectExportUrl = (id: number): string => `/api/projects/${id}/export`
export const albumExportUrl = (id: number): string => `/api/collections/${id}/export`
export const diagnosticsUrl = (): string => '/api/system/diagnostics.zip'

// local permissions + audit
export const getPermissions = () => apiFetch<PermissionsState>('/api/local/permissions', { headers: H() })
export const setPin = (pin: string) => send<{ pin_set: boolean }>('/api/local/permissions/pin', { pin })
export const removePin = () => apiFetch('/api/local/permissions/pin', { method: 'DELETE', headers: H() })
export async function unlock(pin: string): Promise<void> { setAdminToken((await apiJson<{ token: string }>('/api/local/permissions/unlock', { pin })).token) }
export async function lock(): Promise<void> { await apiFetch('/api/local/permissions/lock', { method: 'POST', headers: H() }); setAdminToken('') }
export const getAudit = (deniedOnly = false, limit = 100) =>
  apiFetch<{ items: AuditItem[]; chain: { ok: boolean; count: number } }>(`/api/local/audit?limit=${limit}${deniedOnly ? '&denied_only=true' : ''}`)

// library
export const reorderCollection = (id: number, trackIds: number[]) => apiJson<{ track_ids: number[] }>(`/api/collections/${id}/order`, { track_ids: trackIds }, 'PUT')
export const setCollectionMeta = (id: number, meta: { kind?: 'playlist' | 'album'; description?: string; artwork_track_id?: number | null }) => apiJson(`/api/collections/${id}/meta`, meta, 'PUT')
export const listTrackRevisions = async (id: number): Promise<TrackRevision[]> => (await apiFetch<{ data: TrackRevision[] }>(`/api/tracks/${id}/revisions`)).data
export const getLineage = (id: number) => apiFetch<LineageGraph>(`/api/tracks/${id}/lineage`)
export const updateTrackMeta = (id: number, meta: { title?: string; description?: string }) => apiJson(`/api/tracks/${id}`, meta, 'PUT')
export interface Folder { id: number; name: string; parent_id: number | null; created_at: string }
export const listFolders = async (): Promise<Folder[]> => (await apiFetch<{ data: Folder[] }>('/api/folders')).data
export const createFolder = (name: string) => apiJson<Folder>('/api/folders', { name })
export const renameFolder = (id: number, name: string) => apiJson<Folder>(`/api/folders/${id}`, { name }, 'PUT')
export const deleteFolder = (id: number) => apiFetch(`/api/folders/${id}`, { method: 'DELETE', headers: H() })
export const moveProject = (id: number, folderId: number | null) => apiJson(`/api/projects/${id}/folder`, { folder_id: folderId }, 'PUT')
export interface LyricTiming { track_id: number; lines: { t: number; text: string; confidence: number | null }[]; source: string | null }
export const getLyricTiming = (id: number) => apiFetch<LyricTiming>(`/api/tracks/${id}/lyrics-timing`)
export const putLyricTiming = (id: number, lrc: string) => apiJson<LyricTiming>(`/api/tracks/${id}/lyrics-timing`, { lrc }, 'PUT')
export interface AlignedTiming extends LyricTiming { unaligned?: { line: number; reason: string }[]; audio_used?: string }
export const alignLyricTiming = (id: number) => apiJson<AlignedTiming>(`/api/tracks/${id}/lyrics-timing/align`, {}, 'POST')
export const estimateLyricTiming = (id: number) => apiFetch<LyricTiming>(`/api/tracks/${id}/lyrics-timing/estimate`, { method: 'POST' })
export const getPreflight = (engine: string) => apiFetch<PreflightReport>(`/api/jobs/preflight?engine=${encodeURIComponent(engine)}`)
