// Storage locations (WP-02): the contract is docs/STORAGE_API.md (backend app/api/routes_storage.py). A changed location
// applies after the backend restarts. Nothing here moves or deletes data: a copy (migrate) only reads the old folder.
export const STORAGE_ROLES = [
  'ai_models', 'music_projects', 'voice_profiles', 'generated_music', 'video_score_projects', 'temp', 'model_cache', 'app_backups',
] as const
export type StorageRole = (typeof STORAGE_ROLES)[number]
export type StorageSource = 'env' | 'settings' | 'default'

export interface StorageRoleState {
  role: StorageRole
  label: string
  path: string
  default_path: string
  source: StorageSource
  env_var: string | null
  locked_by_env: boolean
  exists: boolean
  writable: boolean
  creatable: boolean
  free_bytes: number | null
  total_bytes: number | null
  min_free_bytes: number
  warnings: string[]
  applies: string
  active_path: string
  restart_required: boolean
  managed_items: string[] | null
  pending_migration: { from: string; to: string } | null
}

export interface StorageState {
  schema: number
  platform: string
  restart_required: boolean
  settings_file: string
  audit_file: string
  data_dir: string
  roles: StorageRoleState[]
}

export interface ExistingAtOld {
  exists: boolean
  files: number
  bytes: number
  truncated: boolean
}

export interface StorageChange {
  role: StorageRole
  old_path: string
  new_path: string
  changed: boolean
  warnings: string[]
  existing_at_old: ExistingAtOld
  migrate_available: boolean
  note: string
}

export interface StorageValidateResult {
  dry_run: true
  changes: StorageChange[]
}

export interface StorageSaveResult {
  dry_run: false
  changes: StorageChange[]
  state: StorageState
}

/** The PUT / validate body. `null` goes back to the default; roles not listed stay as they are. */
export interface StorageLocationsBody {
  locations: Partial<Record<StorageRole, string | null>>
  allow_network?: boolean
}

export interface MigrateDryRun {
  role: StorageRole
  source: string
  destination: string
  files_total: number
  bytes_total: number
  free_bytes_at_destination: number | null
  dry_run: true
  source_retained: true
}

export interface MigrateStart {
  job_id: string
  state: 'running'
}

export interface MigrateResult {
  copied: number
  skipped_identical: number
  verified: number
  conflicts: unknown[]
  failed: unknown[]
  complete: boolean
  source_retained: boolean
  audit_id: string
  source: string
  destination: string
}

export interface MigrateJob {
  job_id: string
  role: StorageRole
  state: 'running' | 'done' | 'incomplete' | 'failed'
  files_done: number
  files_total: number
  bytes_done: number
  bytes_total: number
  result?: MigrateResult
  error?: { code: string; message: string }
}

export interface AuditEntry {
  id: string
  ts: string
  event: 'set_location' | 'migrate_start' | 'migrate_end' | string
  role?: string
  [key: string]: unknown
}

/** A refusal from the backend: the stable code (docs/STORAGE_API.md) and the backend's own text. */
export class StorageError extends Error {
  code: string
  status: number
  constructor(code: string, message: string, status: number) {
    super(message)
    this.name = 'StorageError'
    this.code = code
    this.status = status
  }
}

/** The desktop's first-run bridge (Electron preload `window.remiqora.storage`); absent in the browser and in dev. */
export interface DesktopStorage {
  get: () => Promise<{ roles: string[]; locations: Partial<Record<string, string>>; file: string; editable: boolean }>
  choose: () => Promise<string | null>
  set: (picked: Partial<Record<string, string | null>>) => Promise<
    { ok: true; locations: Partial<Record<string, string>> } | { ok: false; errors: Record<string, string> }
  >
}

declare global {
  interface Window {
    remiqora?: { storage?: DesktopStorage; setupClaude?: () => Promise<{ ok: boolean; reason?: string; outcome?: 'done' | 'offline' | 'cancelled' | 'failed' | 'busy' }> }
  }
}

const BASE = '/api/settings/storage'

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(url, init)
  const text = await resp.text()
  let data: unknown = undefined
  try {
    data = text ? JSON.parse(text) : undefined
  } catch {
    data = undefined
  }
  if (!resp.ok) {
    const detail = (data as { detail?: unknown } | undefined)?.detail
    if (detail && typeof detail === 'object' && typeof (detail as { code?: unknown }).code === 'string') {
      const d = detail as { code: string; message?: unknown }
      throw new StorageError(d.code, typeof d.message === 'string' ? d.message : d.code, resp.status)
    }
    throw new StorageError('http_error', resp.statusText || `HTTP ${resp.status}`, resp.status)
  }
  return data as T
}

const json = (body: unknown, method: string): RequestInit => ({
  method,
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
})

export const getStorageState = () => request<StorageState>(BASE)

/** Dry run: the PUT's changes and refusals, nothing saved. */
export const validateStorage = (body: StorageLocationsBody) =>
  request<StorageValidateResult>(`${BASE}/validate`, json(body, 'POST'))

/** Saves the locations (all or nothing). Nothing is moved or deleted. */
export const saveStorage = (body: StorageLocationsBody) => request<StorageSaveResult>(BASE, json(body, 'PUT'))

/** Dry run of a copy: what would be copied and whether the destination has room. Starts nothing. */
export const planMigrate = (role: StorageRole) =>
  request<MigrateDryRun>(`${BASE}/migrate`, json({ role, source: null, dry_run: true }, 'POST'))

/** Starts the background copy of the role's old location to its current one. The source is never deleted. */
export const startMigrate = (role: StorageRole) =>
  request<MigrateStart>(`${BASE}/migrate`, json({ role, source: null, dry_run: false }, 'POST'))

export interface RelinkRow { track_id: number; column: string; old: string; new: string }
export interface RelinkResult {
  role: StorageRole
  old_root: string
  new_root: string
  dry_run: boolean
  old_copy_retained: true
  /** dry run: paths that would be rewritten */
  paths_to_update?: number
  /** real run: paths rewritten */
  paths_updated?: number
  tracks: number
  skipped_count: number
  rows: RelinkRow[]
  skipped: { track_id: number; column: string; old: string; reason: string }[]
  backup?: string
}

/** The library relink after a verified copy (dry run lists the rows; a real run backs the database up first). */
export const relinkStorage = (role: StorageRole, dryRun: boolean) =>
  request<RelinkResult>(`${BASE}/relink`, json({ role, dry_run: dryRun }, 'POST'))

export const getMigrateJob = (jobId: string) => request<MigrateJob>(`${BASE}/migrate/${encodeURIComponent(jobId)}`)

export const getStorageAudit = (limit = 100) => request<{ entries: AuditEntry[] }>(`${BASE}/audit?limit=${limit}`)

// ---- pure helpers (no DOM, no i18n: unit-tested in tests/storageHelpers.test.ts) ----

const REFUSAL_CODES = new Set([
  'empty', 'invalid', 'too_long', 'traversal', 'not_absolute', 'network', 'drive_root', 'system_dir', 'install_dir',
  'duplicate', 'not_directory', 'not_writable', 'not_creatable', 'no_space', 'unknown_role', 'env_locked', 'busy',
  'source_not_allowed', 'no_source', 'http_error', 'unsupported_role', 'no_verified_migration', 'db_not_active',
  'location_changed', 'destination_missing', 'backup_failed', 'relink_failed',
])

/** The message key (under storageLocations.refusal) for a refusal code; an unknown code reads as "unknown". */
export function refusalKey(code: string): string {
  return `storageLocations.refusal.${REFUSAL_CODES.has(code) ? code : 'unknown'}`
}

/** A refusal's stable code, or null when the error is not one of the storage refusals. */
export function refusalCodeOf(err: unknown): string | null {
  return err instanceof StorageError ? err.code : null
}

/** The key of a role's source: env, settings (chosen by the user) or default. */
export function sourceKey(source: StorageSource): string {
  return `storageLocations.source.${source}`
}

/** A role is locked when an environment variable sets it: the Change control is disabled then. */
export function isLockedByEnv(role: Pick<StorageRoleState, 'locked_by_env'>): boolean {
  return role.locked_by_env === true
}

/** True when a changed location still waits for a restart (the page-level banner). */
export function restartPending(state: Pick<StorageState, 'restart_required' | 'roles'> | null | undefined): boolean {
  if (!state) return false
  return state.restart_required === true || state.roles.some((r) => r.restart_required)
}

/**
 * The PUT body for the picks of the Change form: a blank field goes back to the default (null), a value is trimmed.
 * Only the given role is sent, so the other roles keep their locations.
 */
export function locationsBody(role: StorageRole, value: string): StorageLocationsBody {
  const v = value.trim()
  return { locations: { [role]: v === '' ? null : v } }
}

/** Free space as "x.x GB" (or MB under a gigabyte); null when the backend could not measure it. */
export function formatSize(bytes: number | null | undefined, locale: string): string | null {
  if (bytes === null || bytes === undefined || !Number.isFinite(bytes)) return null
  if (bytes >= 1e9) return `${new Intl.NumberFormat(locale, { minimumFractionDigits: 1, maximumFractionDigits: 1 }).format(bytes / 1e9)} GB`
  return `${new Intl.NumberFormat(locale, { maximumFractionDigits: 0 }).format(bytes / 1e6)} MB`
}

/** True when a copy's total does not fit the free space the backend reported at the destination. */
export function copyNeedsSpace(plan: Pick<MigrateDryRun, 'bytes_total' | 'free_bytes_at_destination'>): boolean {
  return plan.free_bytes_at_destination !== null && plan.bytes_total > plan.free_bytes_at_destination
}

/** A job keeps being polled while it runs; any other state is final. */
export function isJobRunning(job: Pick<MigrateJob, 'state'>): boolean {
  return job.state === 'running'
}

/** Percent done of a copy for a progress bar (0-100), by bytes when known, else by files. */
export function jobPercent(job: Pick<MigrateJob, 'bytes_done' | 'bytes_total' | 'files_done' | 'files_total'>): number {
  if (job.bytes_total > 0) return Math.min(100, Math.round((job.bytes_done / job.bytes_total) * 100))
  if (job.files_total > 0) return Math.min(100, Math.round((job.files_done / job.files_total) * 100))
  return 0
}

/** The desktop bridge when the app runs in Electron, else null. */
export function desktopStorage(): DesktopStorage | null {
  if (typeof window === 'undefined') return null
  const bridge = window.remiqora?.storage
  return bridge && typeof bridge.get === 'function' && typeof bridge.set === 'function' ? bridge : null
}
