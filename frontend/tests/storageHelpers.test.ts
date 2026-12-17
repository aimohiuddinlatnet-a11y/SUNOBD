// Storage locations (WP-02) frontend helpers: refusal mapping, the PUT body, restart / env-lock state, copy planning,
// progress and the desktop bridge check. Pure functions only; the components are in tests/components/storage*.spec.ts.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import * as S from '../src/api/storage.ts'
import storageEn from '../src/locales/storage.en.ts'
import storageBn from '../src/locales/storage.bn.ts'

const REFUSAL_CODES = [
  'empty', 'invalid', 'too_long', 'traversal', 'not_absolute', 'network', 'drive_root', 'system_dir', 'install_dir',
  'duplicate', 'not_directory', 'not_writable', 'not_creatable', 'no_space', 'unknown_role', 'env_locked',
  'unsupported_role', 'no_verified_migration', 'db_not_active', 'location_changed', 'destination_missing', 'backup_failed', 'relink_failed',
]

test('every backend refusal code has a plain message in English', () => {
  const refusal = (storageEn as { storageLocations: { refusal: Record<string, string> } }).storageLocations.refusal
  for (const code of REFUSAL_CODES) {
    assert.equal(typeof refusal[code], 'string', `missing refusal.${code}`)
    assert.ok(refusal[code].length > 10, `refusal.${code} is too short`)
  }
  // Bengali is a draft: it may lack keys, but must not carry a key English does not have.
  const bn = (storageBn as { storageLocations: { refusal: Record<string, string> } }).storageLocations.refusal
  for (const k of Object.keys(bn)) assert.ok(k in refusal, `bn adds refusal.${k}`)
})

test('refusalKey maps the stable codes and reads an unknown code as unknown', () => {
  assert.equal(S.refusalKey('system_dir'), 'storageLocations.refusal.system_dir')
  assert.equal(S.refusalKey('env_locked'), 'storageLocations.refusal.env_locked')
  assert.equal(S.refusalKey('busy'), 'storageLocations.refusal.busy')
  assert.equal(S.refusalKey('something_new'), 'storageLocations.refusal.unknown')
  assert.equal(S.refusalKey(''), 'storageLocations.refusal.unknown')
})

test('refusalCodeOf reads only a StorageError', () => {
  assert.equal(S.refusalCodeOf(new S.StorageError('network', 'x', 422)), 'network')
  assert.equal(S.refusalCodeOf(new Error('boom')), null)
  assert.equal(S.refusalCodeOf('network'), null)
})

test('locationsBody trims a path, sends a blank field as the default (null) and names only one role', () => {
  assert.deepEqual(S.locationsBody('ai_models', '  D:\\L23\\models  '), { locations: { ai_models: 'D:\\L23\\models' } })
  assert.deepEqual(S.locationsBody('temp', '   '), { locations: { temp: null } })
  assert.deepEqual(S.locationsBody('temp', ''), { locations: { temp: null } })
})

test('restartPending is true for the page or any role, false otherwise', () => {
  const role = { restart_required: false } as never
  assert.equal(S.restartPending(null), false)
  assert.equal(S.restartPending({ restart_required: false, roles: [role] }), false)
  assert.equal(S.restartPending({ restart_required: true, roles: [] }), true)
  assert.equal(S.restartPending({ restart_required: false, roles: [{ restart_required: true } as never] }), true)
})

test('an environment-set role is locked', () => {
  assert.equal(S.isLockedByEnv({ locked_by_env: true }), true)
  assert.equal(S.isLockedByEnv({ locked_by_env: false }), false)
})

test('sourceKey names the three sources', () => {
  assert.equal(S.sourceKey('env'), 'storageLocations.source.env')
  assert.equal(S.sourceKey('settings'), 'storageLocations.source.settings')
  assert.equal(S.sourceKey('default'), 'storageLocations.source.default')
})

test('copyNeedsSpace refuses only when the total does not fit the reported free space', () => {
  assert.equal(S.copyNeedsSpace({ bytes_total: 10, free_bytes_at_destination: 20 }), false)
  assert.equal(S.copyNeedsSpace({ bytes_total: 30, free_bytes_at_destination: 20 }), true)
  assert.equal(S.copyNeedsSpace({ bytes_total: 30, free_bytes_at_destination: null }), false)
})

test('a job is polled only while it runs; percent by bytes, else by files', () => {
  assert.equal(S.isJobRunning({ state: 'running' }), true)
  for (const state of ['done', 'incomplete', 'failed'] as const) assert.equal(S.isJobRunning({ state }), false)
  assert.equal(S.jobPercent({ bytes_done: 50, bytes_total: 200, files_done: 0, files_total: 0 }), 25)
  assert.equal(S.jobPercent({ bytes_done: 0, bytes_total: 0, files_done: 3, files_total: 4 }), 75)
  assert.equal(S.jobPercent({ bytes_done: 0, bytes_total: 0, files_done: 0, files_total: 0 }), 0)
  assert.equal(S.jobPercent({ bytes_done: 999, bytes_total: 10, files_done: 0, files_total: 0 }), 100)
})

test('formatSize gives GB from a gigabyte up and MB below', () => {
  assert.equal(S.formatSize(4_800_000_000, 'en'), '4.8 GB')
  assert.equal(S.formatSize(512_000_000, 'en'), '512 MB')
  assert.equal(S.formatSize(null, 'en'), null)
})

test('desktopStorage is null without the Electron bridge and returns it with one', () => {
  const g = globalThis as { window?: unknown }
  const had = 'window' in g
  delete g.window
  assert.equal(S.desktopStorage(), null)
  g.window = { remiqora: {} }
  assert.equal(S.desktopStorage(), null)
  const bridge = { get: async () => ({}), choose: async () => null, set: async () => ({}) }
  g.window = { remiqora: { storage: bridge } }
  assert.equal(S.desktopStorage(), bridge)
  if (had) g.window = undefined
  else delete g.window
})
