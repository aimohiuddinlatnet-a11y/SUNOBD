// Storage locations in Settings (WP-02, StorageSection.vue): the refusal of a change in words, the restart banner, the
// environment-locked state, the copy of an old location (dry run, confirmation, progress, result) and the audit list.
// The backend is a fetch stub answering with the wire shapes of docs/STORAGE_API.md.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { flushPromises } from '@vue/test-utils'
import StorageSection from '../../src/views/models/StorageSection.vue'
import { mountWith } from './helpers'

const ROLES = ['ai_models', 'music_projects', 'voice_profiles', 'generated_music', 'video_score_projects', 'temp', 'model_cache', 'app_backups']

function roleState(role: string, over: Record<string, unknown> = {}) {
  return {
    role, label: role, path: `D:\\L23\\${role}`, default_path: `C:\\L23\\${role}`, source: 'default', env_var: null, locked_by_env: false,
    exists: true, writable: true, creatable: false, free_bytes: 50e9, total_bytes: 100e9, min_free_bytes: 64e6, warnings: [],
    applies: 'restart', active_path: `D:\\L23\\${role}`, restart_required: false, managed_items: null, pending_migration: null, ...over,
  }
}
function stateOf(over: Record<string, Record<string, unknown>> = {}, top: Record<string, unknown> = {}) {
  return {
    schema: 1, platform: 'win32', restart_required: false, settings_file: 'C:\\s\\storage.json', audit_file: 'C:\\s\\audit.jsonl',
    data_dir: 'C:\\L23\\data', ...top, roles: ROLES.map((r) => roleState(r, over[r] ?? {})),
  }
}

const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } })
type Handler = (url: string, method: string, body: any) => Response | Promise<Response>
let handler: Handler = () => json({})
let calls: { url: string; method: string; body: any }[] = []

beforeEach(() => {
  calls = []
  vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
    const method = init?.method ?? 'GET'
    const body = init?.body ? JSON.parse(init.body as string) : undefined
    calls.push({ url, method, body })
    return handler(url, method, body)
  }))
})
afterEach(() => { vi.unstubAllGlobals(); document.body.innerHTML = '' })

const button = (w: { findAll: (s: string) => { text: () => string; trigger: (e: string) => Promise<unknown>; attributes: (n: string) => string | undefined; element: Element }[] }, text: string) =>
  w.findAll('button').find((b) => b.text() === text)!

describe('StorageSection', () => {
  it('a refused folder is shown in plain words and cannot be saved', async () => {
    handler = (url, method) => {
      if (url === '/api/settings/storage' && method === 'GET') return json(stateOf())
      if (url === '/api/settings/storage/audit?limit=50') return json({ entries: [] })
      if (url === '/api/settings/storage/validate') return json({ detail: { code: 'system_dir', message: 'Windows folder' } }, 422)
      return json({})
    }
    const w = mountWith(StorageSection)
    await flushPromises()
    await w.find('button[aria-label="Change: AI models"]').trigger('click')
    await w.find('#storage-path-ai_models').setValue('C:\\Windows\\media')
    await w.find('form').trigger('submit')
    await flushPromises()
    const alert = w.find('[role="alert"]')
    expect(alert.exists()).toBe(true)
    expect(alert.text()).toContain('Windows and program folders')
    expect(alert.text()).not.toContain('system_dir')
    const save = button(w, 'Save location')
    expect(save.attributes('disabled')).toBeDefined()
    expect(calls.some((c) => c.url.endsWith('/validate') && c.body.locations.ai_models === 'C:\\Windows\\media')).toBe(true)
    expect(calls.some((c) => c.method === 'PUT')).toBe(false)
  })

  it('a default folder that does not exist yet but can be created says "Will be created", not "Not writable"', async () => {
    handler = (url) => (url === '/api/settings/storage'
      ? json(stateOf({ temp: { exists: false, writable: false, creatable: true }, app_backups: { exists: false, writable: false, creatable: false } }))
      : json({ entries: [] }))
    const w = mountWith(StorageSection)
    await flushPromises()
    const texts = w.findAll('dd').map((d) => d.text())
    expect(texts.filter((x) => x === 'Will be created')).toHaveLength(1)
    expect(texts.filter((x) => x === 'Not writable')).toHaveLength(1) // the uncreatable one stays a real warning
  })

  it('"Use default" sends null, checks it at once and Save is then enabled', async () => {
    handler = (url, method) => {
      if (url === '/api/settings/storage' && method === 'GET') return json(stateOf({ temp: { source: 'settings' } }))
      if (url === '/api/settings/storage/validate') return json({ changes: [{ role: 'temp', warnings: [] }] })
      return json({ entries: [] })
    }
    const w = mountWith(StorageSection)
    await flushPromises()
    await w.find('button[aria-label="Change: Temporary files"]').trigger('click')
    await button(w, 'Use default').trigger('click')
    await flushPromises()
    expect(calls.find((c) => c.url.endsWith('/validate'))!.body.locations.temp).toBeNull()
    expect(button(w, 'Save location').attributes('disabled')).toBeUndefined()
  })

  it('the restart banner shows while a changed location waits for a restart', async () => {
    handler = (url) => {
      if (url === '/api/settings/storage') return json(stateOf({ temp: { restart_required: true, active_path: 'C:\\old' } }, { restart_required: true }))
      return json({ entries: [] })
    }
    const w = mountWith(StorageSection)
    await flushPromises()
    expect(w.find('[role="status"]').text()).toContain('Restart the app to use it')
  })

  it('no banner when nothing waits for a restart', async () => {
    handler = (url) => (url === '/api/settings/storage' ? json(stateOf()) : json({ entries: [] }))
    const w = mountWith(StorageSection)
    await flushPromises()
    expect(w.text()).not.toContain('Restart the app to use it')
  })

  it('an environment-locked role cannot be changed and says which variable sets it', async () => {
    handler = (url) => (url === '/api/settings/storage'
      ? json(stateOf({ ai_models: { source: 'env', env_var: 'L23_STORAGE_AI_MODELS', locked_by_env: true } }))
      : json({ entries: [] }))
    const w = mountWith(StorageSection)
    await flushPromises()
    const change = w.find('button[aria-label="Change: AI models"]')
    expect(change.attributes('disabled')).toBeDefined()
    expect(w.text()).toContain('L23_STORAGE_AI_MODELS')
    expect(w.find('button[aria-label="Change: Music projects"]').attributes('disabled')).toBeUndefined()
  })

  it('a copy: dry run first, totals and free space, then the job is polled to its result; the old copy is kept', async () => {
    let getJob = 0
    let pending: unknown = { from: 'C:\\old\\projects', to: 'D:\\L23\\data' }
    handler = (url, method, body) => {
      if (url === '/api/settings/storage' && method === 'GET') return json(stateOf({ music_projects: { pending_migration: pending } }))
      if (url === '/api/settings/storage/audit?limit=50') return json({ entries: [{ id: 'a1', ts: '2026-12-01T10:00:00Z', event: 'set_location', role: 'music_projects' }] })
      if (url === '/api/settings/storage/migrate' && body.dry_run) {
        return json({ role: 'music_projects', source: 'C:\\old\\projects', destination: 'D:\\L23\\data', files_total: 12, bytes_total: 3_400_000_000, free_bytes_at_destination: 50e9, dry_run: true, source_retained: true })
      }
      if (url === '/api/settings/storage/migrate' && !body.dry_run) return json({ job_id: 'j1', state: 'running' })
      if (url === '/api/settings/storage/migrate/j1') {
        getJob += 1
        if (getJob === 1) return json({ job_id: 'j1', role: 'music_projects', state: 'running', files_done: 5, files_total: 12, bytes_done: 1e9, bytes_total: 3.4e9 })
        pending = null
        return json({ job_id: 'j1', role: 'music_projects', state: 'done', files_done: 12, files_total: 12, bytes_done: 3.4e9, bytes_total: 3.4e9,
          result: { copied: 12, skipped_identical: 0, verified: 12, conflicts: [], failed: [], complete: true, source_retained: true, audit_id: 'x', source: 'C:\\old\\projects', destination: 'D:\\L23\\data' } })
      }
      return json({})
    }
    const w = mountWith(StorageSection)
    await flushPromises()
    // the old location's contents are shown from the dry run, with the explicit copy button
    expect(w.text()).toContain('Data at the old location: 12 files')
    expect(w.text()).toContain('The old copy is kept')
    await w.find('button[aria-label="Copy data to new location: Music projects"]').trigger('click')
    await flushPromises()
    expect(w.text()).toContain('Copy 12 files')
    expect(w.text()).toContain('D:\\L23\\data')
    expect(w.text()).toContain('Free space there')
    expect(calls.some((c) => c.url.endsWith('/migrate') && c.body.dry_run === true)).toBe(true)
    expect(calls.some((c) => c.url.endsWith('/migrate') && c.body.dry_run === false)).toBe(false)
    await button(w, 'Start the copy').trigger('click')
    await flushPromises()
    expect(w.text()).toContain('Copying: 5 of 12 files (29%)')
    // the job is polled once a second until it is done
    await new Promise((r) => setTimeout(r, 1100))
    await flushPromises()
    expect(w.text()).toContain('Copy finished: 12 copied, 12 verified by SHA-256, 0 already there.')
    expect(calls.filter((c) => c.url === '/api/settings/storage/migrate/j1').length).toBeGreaterThanOrEqual(2)
    expect(calls.some((c) => c.method === 'DELETE')).toBe(false)
  })

  it('a copy that does not fit is not started', async () => {
    handler = (url, method, body) => {
      if (url === '/api/settings/storage' && method === 'GET') return json(stateOf({ music_projects: { pending_migration: { from: 'C:\\old', to: 'D:\\n' } } }))
      if (url.endsWith('/migrate') && body.dry_run) return json({ files_total: 3, bytes_total: 9e9, free_bytes_at_destination: 1e9, destination: 'D:\\n' })
      return json({ entries: [] })
    }
    const w = mountWith(StorageSection)
    await flushPromises()
    await w.find('button[aria-label="Copy data to new location: Music projects"]').trigger('click')
    await flushPromises()
    expect(w.find('[role="alert"]').text()).toContain('not enough free space')
    expect(button(w, 'Start the copy').attributes('disabled')).toBeDefined()
  })

  it('relink is offered only after a finished verified copy: dry run first, then confirmed; a refusal is shown', async () => {
    let pending: unknown = { from: 'C:\\old\\files', to: 'D:\\L23\\files' }
    let refuse = false
    handler = (url, method, body) => {
      if (url === '/api/settings/storage' && method === 'GET') return json(stateOf({ generated_music: { pending_migration: pending } }))
      if (url === '/api/settings/storage/audit?limit=50') return json({ entries: [] })
      if (url === '/api/settings/storage/migrate' && body.dry_run) return json({ files_total: 2, bytes_total: 10, free_bytes_at_destination: 50e9, destination: 'D:\\L23\\files' })
      if (url === '/api/settings/storage/migrate' && !body.dry_run) return json({ job_id: 'j2', state: 'running' })
      if (url === '/api/settings/storage/migrate/j2') {
        pending = null
        return json({ job_id: 'j2', role: 'generated_music', state: 'done', files_done: 2, files_total: 2, bytes_done: 10, bytes_total: 10,
          result: { copied: 2, skipped_identical: 0, verified: 2, conflicts: [], failed: [], complete: true, source_retained: true, audit_id: 'x', source: 'a', destination: 'b' } })
      }
      if (url === '/api/settings/storage/relink') {
        if (refuse) return json({ detail: { code: 'db_not_active', message: 'x' } }, 409)
        return json(body.dry_run
          ? { role: 'generated_music', dry_run: true, paths_to_update: 9, tracks: 3, skipped_count: 1, rows: [], skipped: [], old_copy_retained: true }
          : { role: 'generated_music', dry_run: false, paths_updated: 9, tracks: 3, skipped_count: 1, rows: [], skipped: [], backup: 'D:\\b\\pre.db', old_copy_retained: true })
      }
      return json({})
    }
    const w = mountWith(StorageSection)
    await flushPromises()
    expect(w.text()).not.toContain('Relink library to the new copy')  // not before a copy
    await w.find('button[aria-label="Copy data to new location: Generated music"]').trigger('click')
    await flushPromises()
    await button(w, 'Start the copy').trigger('click')
    await flushPromises()
    expect(w.text()).toContain('Copy finished')
    await button(w, 'Relink library to the new copy').trigger('click')
    await flushPromises()
    expect(w.text()).toContain('9 paths in 3 tracks')
    expect(calls.some((c) => c.url.endsWith('/relink') && c.body.dry_run === true)).toBe(true)
    expect(calls.some((c) => c.url.endsWith('/relink') && c.body.dry_run === false)).toBe(false)  // dry run first, nothing written
    await button(w, 'Relink now').trigger('click')
    await flushPromises()
    expect(calls.some((c) => c.url.endsWith('/relink') && c.body.dry_run === false)).toBe(true)
    expect(w.text()).toContain('Relinked 9 paths in 3 tracks')
    expect(w.text()).toContain('pre.db')
    expect(calls.some((c) => c.method === 'DELETE')).toBe(false)
  })

  it('a relink refusal is shown in words and nothing else happens', async () => {
    handler = (url, method, body) => {
      if (url === '/api/settings/storage' && method === 'GET') return json(stateOf({ generated_music: { pending_migration: { from: 'C:\\o', to: 'D:\\n' } } }))
      if (url === '/api/settings/storage/audit?limit=50') return json({ entries: [] })
      if (url === '/api/settings/storage/migrate' && body.dry_run) return json({ files_total: 1, bytes_total: 1, free_bytes_at_destination: 50e9, destination: 'D:\\n' })
      if (url === '/api/settings/storage/migrate' && !body.dry_run) return json({ job_id: 'j3', state: 'running' })
      if (url === '/api/settings/storage/migrate/j3') return json({ job_id: 'j3', role: 'generated_music', state: 'done', files_done: 1, files_total: 1, bytes_done: 1, bytes_total: 1,
        result: { copied: 1, skipped_identical: 0, verified: 1, conflicts: [], failed: [], complete: true, source_retained: true, audit_id: 'x', source: 'a', destination: 'b' } })
      if (url === '/api/settings/storage/relink') return json({ detail: { code: 'db_not_active', message: 'x' } }, 409)
      return json({})
    }
    const w = mountWith(StorageSection)
    await flushPromises()
    await w.find('button[aria-label="Copy data to new location: Generated music"]').trigger('click')
    await flushPromises()
    await button(w, 'Start the copy').trigger('click')
    await flushPromises()
    await button(w, 'Relink library to the new copy').trigger('click')
    await flushPromises()
    expect(w.text()).toContain('Restart the app')
    expect(calls.filter((c) => c.url.endsWith('/relink')).length).toBe(1)
  })

  it('the change history lists the events with their role', async () => {
    handler = (url) => (url === '/api/settings/storage' ? json(stateOf())
      : json({ entries: [{ id: 'a1', ts: '2026-12-01T10:00:00Z', event: 'set_location', role: 'music_projects' }] }))
    const w = mountWith(StorageSection)
    await flushPromises()
    expect(w.text()).toContain('Location changed · Music projects')
  })
})
