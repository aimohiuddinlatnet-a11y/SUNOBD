<script setup lang="ts">
// Data safety: backups (hash-checked, dry-run restore), project history, portable archives, diagnostics bundle, local
// admin PIN and the audit viewer. Backend: routes_library_ext.py / routes_local_perms.py. Nothing leaves this computer.
import { computed, onMounted, ref } from 'vue'
import { useRoute } from 'vue-router'
import { useI18n } from 'vue-i18n'
import * as api from '../../api/dataSafety'
import * as projectsApi from '../../api/projects'
import type { ProjectSummary } from '../../api/projects'

const { t } = useI18n()
const route = useRoute()
const error = ref('')
const note = ref('')
const fail = (e: unknown) => { error.value = t('dataSafety.error', { message: e instanceof Error ? e.message : String(e) }) }
const BTN = 'rounded-lg border border-border px-3 py-1.5 text-sm text-text transition-colors hover:border-accent1/50 hover:bg-accent1/10 disabled:opacity-50'
const CARD = 'rounded-2xl border border-border bg-panel p-4'

// ---- backups
const backups = ref<api.BackupItem[]>([])
const schedule = ref<api.BackupSettings>({ interval_hours: 0, keep: 10, last_auto: null })
const backupMsg = ref('')
const restorePlan = ref<{ id: string; text: string } | null>(null)
const busy = ref(false)
async function loadBackups() {
  try {
    const r = await api.listBackups()
    backups.value = r.data
    schedule.value = r.settings
  } catch (e) { fail(e) }
}
async function backupNow() {
  busy.value = true
  try { await api.createBackup(); await loadBackups() } catch (e) { fail(e) } finally { busy.value = false }
}
async function verify(id: string) {
  try { await api.verifyBackup(id); backupMsg.value = t('dataSafety.backups.ok') } catch (e) { fail(e) }
}
async function planRestore(id: string) {
  try {
    const r = await api.restoreBackup(id, true)
    restorePlan.value = { id, text: t('dataSafety.backups.dryRun', {
      tracks: r.backup_counts.tracks ?? 0, projects: r.backup_counts.projects ?? 0, liveTracks: r.live_counts.tracks ?? 0, liveProjects: r.live_counts.projects ?? 0 }) }
  } catch (e) { fail(e) }
}
async function doRestore() {
  if (!restorePlan.value) return
  try {
    const r = await api.restoreBackup(restorePlan.value.id, false)
    backupMsg.value = t('dataSafety.backups.restored', { id: r.safety_backup ?? '' })
    restorePlan.value = null
    await loadBackups()
  } catch (e) { fail(e) }
}
async function removeBackup(id: string) {
  try { await api.deleteBackup(id); await loadBackups() } catch (e) { fail(e) }
}
const scheduleChoice = computed({
  get: () => (schedule.value.interval_hours >= 168 ? 'weekly' : schedule.value.interval_hours >= 24 ? 'daily' : 'off'),
  set: (v: string) => { void saveSchedule(v === 'weekly' ? 168 : v === 'daily' ? 24 : 0) },
})
async function saveSchedule(hours: number) {
  try { schedule.value = await api.setBackupSchedule(hours, schedule.value.keep) } catch (e) { fail(e) }
}

// ---- project history + archives
const projects = ref<ProjectSummary[]>([])
const projectId = ref<number | null>(null)
const revisions = ref<api.Revision[]>([])
async function loadRevisions() {
  revisions.value = projectId.value == null ? [] : await api.listRevisions(projectId.value).catch((e) => { fail(e); return [] })
}
async function restoreRev(rev: number) {
  if (projectId.value == null) return
  try { await api.restoreRevision(projectId.value, rev); note.value = t('dataSafety.history.restored'); await loadRevisions() } catch (e) { fail(e) }
}
const importMsg = ref('')
async function onArchive(ev: Event) {
  const input = ev.target as HTMLInputElement
  const file = input.files?.[0]
  if (!file) return
  importMsg.value = t('dataSafety.archives.checking')
  try {
    const r = await api.importArchive(file)
    importMsg.value = t('dataSafety.archives.report', { tracks: r.tracks, sig: r.signature_valid ? t('dataSafety.archives.sigOk') : t('dataSafety.archives.sigNo') })
    projects.value = await projectsApi.listProjects()
  } catch (e) { importMsg.value = ''; fail(e) }
  input.value = ''
}

// ---- folders for projects
const folders = ref<api.Folder[]>([])
const folderName = ref('')
async function loadFolders() {
  try { folders.value = await api.listFolders(); projects.value = await projectsApi.listProjects() } catch (e) { fail(e) }
}
async function addFolder() {
  try { await api.createFolder(folderName.value); folderName.value = ''; await loadFolders() } catch (e) { fail(e) }
}
async function dropFolder(id: number) {
  try { await api.deleteFolder(id); await loadFolders() } catch (e) { fail(e) }
}
async function fileProject(p: ProjectSummary, ev: Event) {
  const v = (ev.target as HTMLSelectElement).value
  try { await api.moveProject(p.id, v === '' ? null : Number(v)); await loadFolders() } catch (e) { fail(e) }
}

// ---- local admin + audit
const perms = ref<api.PermissionsState | null>(null)
const pin = ref('')
const deniedOnly = ref(false)
const audit = ref<{ items: api.AuditItem[]; chain: { ok: boolean; count: number } } | null>(null)
async function loadPerms() {
  try { perms.value = await api.getPermissions(); audit.value = await api.getAudit(deniedOnly.value) } catch (e) { fail(e) }
}
async function pinAction(kind: 'set' | 'unlock' | 'lock' | 'remove') {
  error.value = ''
  try {
    if (kind === 'set') await api.setPin(pin.value)
    else if (kind === 'unlock') await api.unlock(pin.value)
    else if (kind === 'lock') await api.lock()
    else await api.removePin()
    pin.value = ''
  } catch (e) { fail(e) }
  await loadPerms()
}

onMounted(async () => {
  await Promise.all([loadBackups(), loadPerms(), loadFolders()])
  try {
    projects.value = await projectsApi.listProjects()
    const q = Number(route.query.project)
    projectId.value = Number.isFinite(q) && projects.value.some((p) => p.id === q) ? q : (projects.value[0]?.id ?? null)
    await loadRevisions()
  } catch (e) { fail(e) }
})
</script>

<template>
  <div class="w-full space-y-6" data-testid="data-safety">
    <div class="max-w-3xl">
      <h1 class="text-2xl font-semibold text-text">{{ t('dataSafety.title') }}</h1>
      <p class="mt-1.5 text-sm leading-relaxed text-text-dim">{{ t('dataSafety.lead') }}</p>
    </div>
    <p v-if="error" role="alert" data-testid="ds-error" class="rounded-lg border border-status-failed/40 bg-status-failed/10 px-3 py-2 text-sm text-status-failed">{{ error }}</p>
    <p v-if="note" role="status" class="text-sm text-status-done">{{ note }}</p>

    <section :class="CARD" aria-labelledby="ds-backups">
      <h2 id="ds-backups" class="text-lg font-semibold text-text">{{ t('dataSafety.backups.title') }}</h2>
      <p class="mt-1 text-sm text-text-dim">{{ t('dataSafety.backups.hint') }}</p>
      <div class="mt-3 flex flex-wrap items-center gap-3">
        <button type="button" :class="BTN" :disabled="busy" data-testid="backup-now" @click="backupNow">{{ t('dataSafety.backups.now') }}</button>
        <label class="flex items-center gap-2 text-sm text-text-dim">
          {{ t('dataSafety.backups.schedule') }}
          <select v-model="scheduleChoice" class="rounded-lg border border-border bg-panel-2 px-2 py-1 text-sm text-text" data-testid="backup-schedule">
            <option value="off">{{ t('dataSafety.backups.off') }}</option>
            <option value="daily">{{ t('dataSafety.backups.daily') }}</option>
            <option value="weekly">{{ t('dataSafety.backups.weekly') }}</option>
          </select>
        </label>
      </div>
      <p v-if="backupMsg" role="status" class="mt-2 text-sm text-status-done">{{ backupMsg }}</p>
      <p v-if="!backups.length" class="mt-3 text-sm text-text-dim">{{ t('dataSafety.backups.none') }}</p>
      <ul v-else class="mt-3 divide-y divide-border/60" data-testid="backup-list">
        <li v-for="b in backups" :key="b.id" class="flex flex-wrap items-center gap-3 py-2 text-sm">
          <span class="min-w-0 flex-1 truncate text-text">{{ b.id }}</span>
          <span class="text-xs text-text-dim">{{ b.label }} · {{ t('dataSafety.backups.counts', { tracks: b.counts?.tracks ?? 0, projects: b.counts?.projects ?? 0 }) }}</span>
          <button type="button" :class="BTN" @click="verify(b.id)">{{ t('dataSafety.backups.verify') }}</button>
          <button type="button" :class="BTN" data-testid="backup-restore" @click="planRestore(b.id)">{{ t('dataSafety.backups.restore') }}</button>
          <button type="button" :class="BTN" @click="removeBackup(b.id)">{{ t('dataSafety.backups.delete') }}</button>
        </li>
      </ul>
      <div v-if="restorePlan" class="mt-3 rounded-lg border border-status-queued/50 bg-status-queued/10 p-3 text-sm text-text" role="alertdialog" data-testid="restore-plan">
        <p>{{ restorePlan.text }}</p>
        <div class="mt-2 flex gap-2">
          <button type="button" :class="BTN" data-testid="restore-confirm" @click="doRestore">{{ t('dataSafety.backups.confirm') }}</button>
          <button type="button" :class="BTN" @click="restorePlan = null">{{ t('common.cancel') }}</button>
        </div>
      </div>
    </section>

    <section :class="CARD" aria-labelledby="ds-history">
      <h2 id="ds-history" class="text-lg font-semibold text-text">{{ t('dataSafety.history.title') }}</h2>
      <p class="mt-1 text-sm text-text-dim">{{ t('dataSafety.history.hint') }}</p>
      <label class="mt-3 flex items-center gap-2 text-sm text-text-dim">
        {{ t('dataSafety.history.pick') }}
        <select v-model="projectId" class="rounded-lg border border-border bg-panel-2 px-2 py-1 text-sm text-text" data-testid="history-project" @change="loadRevisions">
          <option v-for="p in projects" :key="p.id" :value="p.id">{{ p.name }}</option>
        </select>
      </label>
      <p v-if="!revisions.length" class="mt-3 text-sm text-text-dim">{{ t('dataSafety.history.none') }}</p>
      <ul v-else class="mt-3 divide-y divide-border/60" data-testid="revision-list">
        <li v-for="r in revisions" :key="r.id" class="flex flex-wrap items-center gap-3 py-2 text-sm">
          <time class="tabular-nums text-text">{{ r.created_at }}</time>
          <span class="text-xs text-text-dim">{{ t(`dataSafety.history.source.${r.source}`) }} · {{ r.name }}</span>
          <button type="button" :class="[BTN, 'ms-auto']" @click="restoreRev(r.id)">{{ t('dataSafety.history.restore') }}</button>
        </li>
      </ul>
    </section>

    <section :class="CARD" aria-labelledby="ds-folders">
      <h2 id="ds-folders" class="text-lg font-semibold text-text">{{ t('dataSafety.folders.title') }}</h2>
      <p class="mt-1 text-sm text-text-dim">{{ t('dataSafety.folders.hint') }}</p>
      <form class="mt-3 flex gap-2" @submit.prevent="addFolder">
        <input v-model="folderName" maxlength="80" class="rounded-lg border border-border bg-panel-2 px-2 py-1 text-sm text-text" :placeholder="t('dataSafety.folders.name')" :aria-label="t('dataSafety.folders.name')" data-testid="folder-name" />
        <button type="submit" :class="BTN" data-testid="folder-add">{{ t('dataSafety.folders.add') }}</button>
      </form>
      <ul class="mt-3 divide-y divide-border/60 text-sm" data-testid="folder-list">
        <li v-for="f in folders" :key="f.id" class="flex items-center gap-3 py-1.5">
          <span class="min-w-0 flex-1 truncate text-text">{{ f.name }} <span class="text-xs text-text-dim">({{ projects.filter((p) => p.folder_id === f.id).length }})</span></span>
          <button type="button" :class="BTN" @click="dropFolder(f.id)">{{ t('dataSafety.backups.delete') }}</button>
        </li>
      </ul>
      <ul v-if="folders.length" class="mt-3 divide-y divide-border/60 text-sm">
        <li v-for="p in projects" :key="p.id" class="flex items-center gap-3 py-1.5">
          <span class="min-w-0 flex-1 truncate text-text">{{ p.name }}</span>
          <select class="rounded-lg border border-border bg-panel-2 px-2 py-1 text-sm text-text" :value="p.folder_id ?? ''" :aria-label="t('dataSafety.folders.fileIn', { name: p.name })" data-testid="project-folder" @change="fileProject(p, $event)">
            <option value="">{{ t('dataSafety.folders.top') }}</option>
            <option v-for="f in folders" :key="f.id" :value="f.id">{{ f.name }}</option>
          </select>
        </li>
      </ul>
    </section>

    <section :class="CARD" aria-labelledby="ds-archives">
      <h2 id="ds-archives" class="text-lg font-semibold text-text">{{ t('dataSafety.archives.title') }}</h2>
      <p class="mt-1 text-sm text-text-dim">{{ t('dataSafety.archives.hint') }}</p>
      <div class="mt-3 flex flex-wrap items-center gap-3">
        <a v-if="projectId != null" :href="api.projectExportUrl(projectId)" :class="BTN" data-testid="export-project" download>{{ t('dataSafety.archives.export') }}</a>
        <label class="flex min-w-0 max-w-full flex-wrap items-center gap-2 text-sm text-text-dim">
          {{ t('dataSafety.archives.import') }}
          <input type="file" accept=".zip,application/zip" class="min-w-0 max-w-full" data-testid="import-archive" @change="onArchive" />
        </label>
      </div>
      <p v-if="importMsg" role="status" class="mt-2 text-sm text-status-done" data-testid="import-msg">{{ importMsg }}</p>
    </section>

    <section :class="CARD" aria-labelledby="ds-diag">
      <h2 id="ds-diag" class="text-lg font-semibold text-text">{{ t('dataSafety.diagnostics.title') }}</h2>
      <p class="mt-1 text-sm text-text-dim">{{ t('dataSafety.diagnostics.hint') }}</p>
      <a :href="api.diagnosticsUrl()" :class="[BTN, 'mt-3 inline-block']" data-testid="diag-download" download>{{ t('dataSafety.diagnostics.download') }}</a>
    </section>

    <section :class="CARD" aria-labelledby="ds-perms">
      <h2 id="ds-perms" class="text-lg font-semibold text-text">{{ t('dataSafety.perms.title') }}</h2>
      <p class="mt-1 text-sm text-text-dim">{{ t('dataSafety.perms.hint') }}</p>
      <p v-if="perms" class="mt-3 text-sm font-medium text-text" data-testid="role">{{ t(`dataSafety.perms.role.${perms.role}`) }}</p>
      <div class="mt-3 flex flex-wrap items-center gap-2">
        <input v-model="pin" type="password" autocomplete="off" class="rounded-lg border border-border bg-panel-2 px-2 py-1 text-sm text-text" :placeholder="t('dataSafety.perms.pin')" :aria-label="t('dataSafety.perms.pin')" data-testid="pin" />
        <button v-if="perms && !perms.pin_set" type="button" :class="BTN" data-testid="pin-set" @click="pinAction('set')">{{ t('dataSafety.perms.set') }}</button>
        <template v-else-if="perms">
          <button v-if="perms.role !== 'admin'" type="button" :class="BTN" data-testid="pin-unlock" @click="pinAction('unlock')">{{ t('dataSafety.perms.unlock') }}</button>
          <template v-else>
            <button type="button" :class="BTN" data-testid="pin-lock" @click="pinAction('lock')">{{ t('dataSafety.perms.lock') }}</button>
            <button type="button" :class="BTN" @click="pinAction('remove')">{{ t('dataSafety.perms.remove') }}</button>
          </template>
        </template>
      </div>
      <h3 class="mt-5 text-sm font-semibold text-text">{{ t('dataSafety.perms.auditTitle') }}</h3>
      <label class="mt-1 flex items-center gap-2 text-sm text-text-dim">
        <input v-model="deniedOnly" type="checkbox" data-testid="denied-only" @change="loadPerms" />
        {{ t('dataSafety.perms.deniedOnly') }}
      </label>
      <p v-if="audit" class="mt-2 text-xs" :class="audit.chain.ok ? 'text-status-done' : 'text-status-failed'">
        {{ audit.chain.ok ? t('dataSafety.perms.chainOk', { n: audit.chain.count }) : t('dataSafety.perms.chainBad') }}
      </p>
      <p v-if="audit && !audit.items.length" class="mt-2 text-sm text-text-dim">{{ t('dataSafety.perms.empty') }}</p>
      <ul v-else-if="audit" class="mt-2 max-h-72 divide-y divide-border/60 overflow-auto text-xs" data-testid="audit-list">
        <li v-for="a in audit.items" :key="a.id" class="flex flex-wrap gap-x-3 py-1.5">
          <time class="tabular-nums text-text-dim">{{ a.ts }}</time>
          <span class="font-medium text-text">{{ a.action }}</span>
          <span class="text-text-dim">{{ a.actor }} · {{ a.subject }}</span>
        </li>
      </ul>
    </section>
  </div>
</template>
