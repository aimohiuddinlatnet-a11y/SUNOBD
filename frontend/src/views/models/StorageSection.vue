<script setup lang="ts">
// Models and settings, "Storage locations": where each kind of data lives (docs/STORAGE_API.md). A change is checked
// first (the backend's dry run: warnings or the refusal in plain words), then saved; it applies after a restart. Data
// is never moved by a change. A copy of the old location is offered explicitly: planned (dry run), confirmed, then run
// in the background with progress. The old copy is kept, and the library's audio paths keep pointing at it until relinked.
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import {
  STORAGE_ROLES, copyNeedsSpace, desktopStorage, formatSize, getMigrateJob, getStorageAudit, getStorageState, isJobRunning,
  isLockedByEnv, jobPercent, locationsBody, planMigrate, refusalCodeOf, refusalKey, restartPending, saveStorage, sourceKey,
  startMigrate, validateStorage, relinkStorage,
} from '../../api/storage'
import type {
  AuditEntry, ExistingAtOld, MigrateDryRun, MigrateJob, RelinkResult, StorageLocationsBody, StorageRole, StorageRoleState, StorageState,
} from '../../api/storage'
import SaveIcon from '../../components/shared/icons/SaveIcon.vue'

const { t, locale } = useI18n()
const bridge = desktopStorage()
/** How often a running copy is asked for its progress. */
const POLL_MS = 1000
const EVENTS = ['set_location', 'migrate_start', 'migrate_end']

const state = ref<StorageState | null>(null)
const loadError = ref<string | null>(null)
const audit = ref<AuditEntry[]>([])
const auditError = ref<string | null>(null)
/** Old-location contents per role (from the dry run or the save): the files and bytes a copy would move. */
const existing = ref<Partial<Record<StorageRole, ExistingAtOld>>>({})
const savedRole = ref<StorageRole | null>(null)

// ---- the Change form (one role at a time) ----
const editing = ref<StorageRole | null>(null)
const draft = ref('')
const checking = ref(false)
const saving = ref(false)
/** The refusal of the last check or save, in words. */
const formError = ref<string | null>(null)
/** The body the last successful check was for: Save is only enabled while the draft is still that. */
const checked = ref<{ body: StorageLocationsBody; warnings: string[] } | null>(null)
const draftChecked = computed(() => {
  const role = editing.value
  return !!role && !!checked.value && JSON.stringify(checked.value.body) === JSON.stringify(locationsBody(role, draft.value))
})

// ---- the copy of an old location ----
type CopyPhase = 'planning' | 'confirm' | 'running' | 'finished' | 'failed'
interface CopyState { role: StorageRole; phase: CopyPhase; plan: MigrateDryRun | null; job: MigrateJob | null; message: string | null }
const copy = ref<CopyState | null>(null)
// ---- the library relink, offered after a finished, verified copy of generated music / the library ----
type RelinkPhase = 'planning' | 'confirm' | 'running' | 'done' | 'failed'
interface RelinkState { role: StorageRole; phase: RelinkPhase; plan: RelinkResult | null; message: string | null }
const relink = ref<RelinkState | null>(null)
const RELINK_ROLES: readonly StorageRole[] = ['generated_music', 'music_projects']
const canRelink = (r: StorageRoleState) => copy.value?.role === r.role && copy.value.phase === 'finished' && copy.value.job?.state === 'done'
  && copy.value.job.result?.complete === true && RELINK_ROLES.includes(r.role) && relink.value?.role !== r.role
async function beginRelink(role: StorageRole) {
  relink.value = { role, phase: 'planning', plan: null, message: null }
  try {
    const plan = await relinkStorage(role, true)
    relink.value = { role, phase: 'confirm', plan, message: null }
  } catch (e) {
    relink.value = { role, phase: 'failed', plan: null, message: refusalText(e) }
  }
}
async function startRelink() {
  const c = relink.value
  if (!c || c.phase !== 'confirm' || !c.plan || !(c.plan.paths_to_update ?? 0)) return
  relink.value = { ...c, phase: 'running' }
  try {
    const res = await relinkStorage(c.role, false)
    relink.value = { ...c, phase: 'done', plan: res, message: t('storageLocations.relinkDone', { paths: res.paths_updated ?? 0, tracks: res.tracks, backup: res.backup ?? '' }) }
  } catch (e) {
    relink.value = { ...c, phase: 'failed', message: refusalText(e) }
  }
}

let pollTimer: ReturnType<typeof setTimeout> | null = null
let alive = true

const roleName = (r: StorageRole) => t(`storageLocations.roles.${r}.name`)
const roleHint = (r: StorageRole) => t(`storageLocations.roles.${r}.hint`)
const sourceText = (r: StorageRoleState) => t(sourceKey(r.source), { name: r.env_var ?? '' })
const sizeOf = (bytes: number) => formatSize(bytes, locale.value) ?? ''
const refusalText = (err: unknown) => t(refusalKey(refusalCodeOf(err) ?? 'http_error'))
const auditEventText = (e: AuditEntry) => (EVENTS.includes(e.event) ? t(`storageLocations.audit.event.${e.event}`) : t('storageLocations.audit.unknownEvent'))
const auditTime = (ts: string) => {
  const d = new Date(ts)
  return Number.isNaN(d.getTime()) ? ts : d.toLocaleString(locale.value)
}
const roleLabelOf = (role: string | undefined) => (role && (STORAGE_ROLES as readonly string[]).includes(role) ? roleName(role as StorageRole) : '')

async function loadState() {
  try {
    const s = await getStorageState()
    state.value = s
    loadError.value = null
    // the old location's contents for every role with a copy pending (a dry run starts nothing)
    await Promise.allSettled(s.roles.filter((r) => r.pending_migration).map(async (r) => {
      const plan = await planMigrate(r.role)
      existing.value = { ...existing.value, [r.role]: { exists: true, files: plan.files_total, bytes: plan.bytes_total, truncated: false } }
    }))
  } catch (e) {
    loadError.value = refusalText(e)
  }
}

async function loadAudit() {
  try {
    audit.value = (await getStorageAudit(50)).entries
    auditError.value = null
  } catch {
    auditError.value = t('storageLocations.loadError')
  }
}

function openChange(r: StorageRoleState) {
  editing.value = r.role
  draft.value = r.source === 'settings' ? r.path : ''
  checked.value = null
  formError.value = null
  savedRole.value = null
}
function closeChange() {
  editing.value = null
  checked.value = null
  formError.value = null
}

/** "Use default": an empty path means the role's default (the body carries null); checked at once so Save is one click away. */
function useDefault() {
  draft.value = ''
  checked.value = null
  formError.value = null
  void check()
}

async function browse() {
  if (!bridge) return
  const picked = await bridge.choose()
  if (picked) {
    draft.value = picked
    checked.value = null
    formError.value = null
  }
}

/** The dry run: the warnings the backend would give, or its refusal in words. Nothing is saved. */
async function check() {
  const role = editing.value
  if (!role) return
  const body = locationsBody(role, draft.value)
  checking.value = true
  formError.value = null
  checked.value = null
  try {
    const res = await validateStorage(body)
    const change = res.changes.find((c) => c.role === role)
    checked.value = { body, warnings: change?.warnings ?? [] }
  } catch (e) {
    formError.value = refusalText(e)
  } finally {
    checking.value = false
  }
}

async function save() {
  const role = editing.value
  if (!role || !checked.value || !draftChecked.value) return
  saving.value = true
  formError.value = null
  try {
    const res = await saveStorage(checked.value.body)
    state.value = res.state
    const change = res.changes.find((c) => c.role === role)
    if (change?.existing_at_old) existing.value = { ...existing.value, [role]: change.existing_at_old }
    savedRole.value = role
    closeChange()
    void loadAudit()
  } catch (e) {
    formError.value = refusalText(e)
  } finally {
    saving.value = false
  }
}

// ---- copy ----
function stopPolling() {
  if (pollTimer !== null) clearTimeout(pollTimer)
  pollTimer = null
}

async function beginCopy(role: StorageRole) {
  stopPolling()
  copy.value = { role, phase: 'planning', plan: null, job: null, message: null }
  try {
    const plan = await planMigrate(role)
    if (copy.value?.role === role) copy.value = { ...copy.value, phase: 'confirm', plan }
  } catch (e) {
    if (copy.value?.role === role) copy.value = { ...copy.value, phase: 'failed', message: refusalText(e) }
  }
}

function cancelCopy() {
  if (copy.value?.phase === 'confirm') copy.value = null
}

async function startCopy() {
  const c = copy.value
  if (!c || c.phase !== 'confirm' || !c.plan || copyNeedsSpace(c.plan)) return
  copy.value = { ...c, phase: 'running', job: null, message: null }
  try {
    const started = await startMigrate(c.role)
    pollJob(c.role, started.job_id)
  } catch (e) {
    copy.value = { ...c, phase: 'failed', message: refusalText(e) }
  }
}

/** Asks the job for its progress every POLL_MS until it is no longer running; the result is shown and the state reloaded. */
function pollJob(role: StorageRole, jobId: string) {
  const tick = async () => {
    pollTimer = null
    if (!alive) return
    const c = copy.value
    if (!c || c.role !== role) return
    try {
      const job = await getMigrateJob(jobId)
      const now = copy.value
      if (!alive || !now || now.role !== role) return
      if (isJobRunning(job)) {
        copy.value = { ...now, phase: 'running', job, message: null }
        pollTimer = setTimeout(tick, POLL_MS)
        return
      }
      copy.value = { ...now, phase: 'finished', job, message: finishedText(job) }
      await loadState()
      void loadAudit()
    } catch (e) {
      if (alive && copy.value?.role === role) copy.value = { ...copy.value, phase: 'failed', message: refusalText(e) }
    }
  }
  void tick()
}

function finishedText(job: MigrateJob): string {
  if (job.state === 'failed') return t('storageLocations.copyFailed', { message: job.error?.message ?? '' })
  const r = job.result
  if (!r) return t('storageLocations.copyFailed', { message: '' })
  if (job.state === 'incomplete' || !r.complete) {
    return t('storageLocations.copyIncomplete', { failed: r.failed.length, conflicts: r.conflicts.length })
  }
  return t('storageLocations.copyDone', { copied: r.copied, verified: r.verified, skipped: r.skipped_identical })
}

const copyPercent = computed(() => (copy.value?.job ? jobPercent(copy.value.job) : 0))

onMounted(() => {
  void loadState()
  void loadAudit()
})
onBeforeUnmount(() => {
  alive = false
  stopPolling()
})
</script>

<template>
  <section class="min-w-0 overflow-hidden rounded-xl border border-border bg-panel" aria-labelledby="storage-heading">
    <div class="flex items-center gap-3 border-b border-border bg-panel-2/60 px-4 py-3">
      <span class="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-accent1/15 text-accent1">
        <SaveIcon class="h-[18px] w-[18px]" />
      </span>
      <h2 id="storage-heading" class="truncate text-base font-semibold text-text">{{ t('storageLocations.title') }}</h2>
    </div>

    <div class="px-4 pb-4">
      <p class="mt-3 text-sm leading-relaxed text-text-dim">{{ t('storageLocations.lead') }}</p>
      <router-link to="/data-safety" class="mt-2 inline-block text-sm text-accent1-text underline underline-offset-2 hover:no-underline">{{ t('dataSafety.title') }}</router-link>

      <p v-if="restartPending(state)" role="status" class="mt-4 rounded-lg border border-status-queued/50 bg-status-queued/10 p-3 text-sm text-text">
        {{ t('storageLocations.restartBanner') }}
      </p>
      <p v-if="savedRole" role="status" class="mt-3 text-xs text-status-done">{{ t('storageLocations.saved') }}</p>
      <p v-if="loadError" role="alert" class="mt-4 rounded-lg bg-status-failed/10 p-3 text-sm text-status-failed">{{ loadError }}</p>
      <p v-else-if="!state" class="mt-4 text-sm text-text-dim">{{ t('storageLocations.loading') }}</p>

      <ul v-else class="mt-4 space-y-3" :aria-label="t('storageLocations.title')">
        <li v-for="r in state.roles" :key="r.role" class="rounded-lg border border-border p-3">
          <div class="flex flex-wrap items-start justify-between gap-2">
            <div class="min-w-0">
              <h3 :id="`storage-name-${r.role}`" class="text-sm font-medium text-text">{{ roleName(r.role) }}</h3>
              <p class="mt-0.5 text-xs leading-relaxed text-text-dim">{{ roleHint(r.role) }}</p>
            </div>
            <span class="shrink-0 rounded-full bg-panel-2 px-2.5 py-1 text-xs text-text-dim">{{ sourceText(r) }}</span>
          </div>

          <dl class="mt-3 grid gap-x-4 gap-y-1 text-xs sm:grid-cols-[7rem_minmax(0,1fr)]">
            <dt class="text-text-dim">{{ t('storageLocations.folder') }}</dt>
            <dd class="min-w-0 break-all font-mono text-text"><code>{{ r.path }}</code></dd>
            <dt class="text-text-dim">{{ t('storageLocations.freeLabel') }}</dt>
            <dd class="text-text">{{ formatSize(r.free_bytes, locale) ? t('storageLocations.free', { size: formatSize(r.free_bytes, locale) }) : t('storageLocations.unknownFree') }}</dd>
            <dt class="text-text-dim">{{ t('storageLocations.statusLabel') }}</dt>
            <dd class="text-text">
              <template v-if="r.writable">{{ t('storageLocations.writable') }}</template>
              <span v-else-if="!r.exists && r.creatable" class="text-text-dim">{{ t('storageLocations.willBeCreated') }}</span>
              <template v-else>{{ t('storageLocations.notWritable') }}</template>
            </dd>
          </dl>

          <p v-if="r.active_path !== r.path" class="mt-2 break-all text-xs text-text-dim">{{ t('storageLocations.activeAt', { path: r.active_path }) }}</p>
          <p v-if="r.managed_items?.length" class="mt-1 text-xs text-text-dim">{{ t('storageLocations.managedItems', { items: r.managed_items.join(', ') }) }}</p>
          <ul v-if="r.warnings.length" class="mt-2 space-y-1 text-xs text-status-queued" :aria-label="t('storageLocations.warningsTitle')">
            <li v-for="w in r.warnings" :key="w">{{ w }}</li>
          </ul>

          <!-- data at the old location: offered as an explicit copy, never done by a change -->
          <div v-if="r.pending_migration" class="mt-3 rounded-lg bg-panel-2/60 p-3 text-xs leading-relaxed">
            <p class="text-text">
              <template v-if="existing[r.role]?.exists && existing[r.role]!.files > 0">
                {{ t('storageLocations.existing', { files: existing[r.role]!.files, size: sizeOf(existing[r.role]!.bytes) }) }}
                <span v-if="existing[r.role]!.truncated">{{ t('storageLocations.existingTruncated') }}</span>
              </template>
              <template v-else>{{ t('storageLocations.existingNone') }}</template>
            </p>
            <p class="mt-1 text-text-dim"><code class="break-all">{{ r.pending_migration.from }}</code></p>
            <p class="mt-1 text-text-dim">{{ t('storageLocations.keptNote') }} {{ t('storageLocations.relinkNote') }}</p>
            <button
              v-if="!copy || copy.role !== r.role || copy.phase === 'finished' || copy.phase === 'failed'"
              type="button"
              class="mt-2 rounded-lg border border-border px-3 py-1.5 text-xs text-text hover:bg-panel disabled:opacity-40"
              :aria-label="`${t('storageLocations.copy')}: ${roleName(r.role)}`"
              :disabled="(copy?.phase === 'running' || copy?.phase === 'planning')"
              @click="beginCopy(r.role)"
            >{{ t('storageLocations.copy') }}</button>
          </div>

          <!-- the copy: planned, confirmed, running, finished -->
          <div v-if="copy && copy.role === r.role" class="mt-3 rounded-lg border border-accent1/40 bg-accent1/5 p-3 text-xs" role="region" :aria-labelledby="`storage-name-${r.role}`">
            <p v-if="copy.phase === 'planning'" role="status" class="text-text-dim">{{ t('storageLocations.copyChecking') }}</p>
            <template v-if="copy.phase === 'confirm' && copy.plan">
              <p role="status" class="text-text">
                {{ t('storageLocations.copyPlan', { files: copy.plan.files_total, size: sizeOf(copy.plan.bytes_total), to: copy.plan.destination, free: formatSize(copy.plan.free_bytes_at_destination, locale) ?? t('storageLocations.unknownFree') }) }}
              </p>
              <p v-if="copyNeedsSpace(copy.plan)" role="alert" class="mt-1 text-status-failed">{{ t('storageLocations.copyNoSpace') }}</p>
              <p class="mt-1 text-text-dim">{{ t('storageLocations.keptNote') }}</p>
              <div class="mt-2 flex flex-wrap gap-2">
                <button type="button" class="accent-gradient rounded-lg px-3 py-1.5 font-semibold text-white disabled:opacity-40" :disabled="copyNeedsSpace(copy.plan)" @click="startCopy">{{ t('storageLocations.copyStart') }}</button>
                <button type="button" class="rounded-lg border border-border px-3 py-1.5 text-text-dim hover:text-text" @click="cancelCopy">{{ t('storageLocations.copyCancelPlan') }}</button>
              </div>
            </template>
            <template v-if="copy.phase === 'running'">
              <p role="status" class="text-text">
                {{ t('storageLocations.copyRunning', { done: copy.job?.files_done ?? 0, total: copy.job?.files_total ?? copy.plan?.files_total ?? 0, percent: copyPercent }) }}
              </p>
              <progress class="mt-2 h-2 w-full" :value="copyPercent" max="100" :aria-label="t('storageLocations.copy')">{{ copyPercent }}%</progress>
            </template>
            <p v-if="(copy.phase === 'finished' || copy.phase === 'failed') && copy.message" :role="copy.phase === 'failed' || copy.job?.state !== 'done' ? 'alert' : 'status'" class="text-text">{{ copy.message }}</p>
          </div>

          <!-- relink: only after a finished, verified copy; dry run first, then confirmed -->
          <div v-if="canRelink(r) || relink?.role === r.role" class="mt-3 rounded-lg border border-border bg-panel-2/40 p-3 text-xs" role="region" :aria-label="t('storageLocations.relinkAction')">
            <button v-if="canRelink(r)" type="button" class="rounded-lg border border-border px-3 py-1.5 text-text hover:bg-panel" @click="beginRelink(r.role)">{{ t('storageLocations.relinkAction') }}</button>
            <p v-if="relink?.phase === 'planning'" role="status" class="text-text-dim">{{ t('storageLocations.relinkChecking') }}</p>
            <template v-if="relink?.phase === 'confirm' && relink.plan">
              <p role="status" class="text-text">
                {{ (relink.plan.paths_to_update ?? 0) > 0 ? t('storageLocations.relinkPlan', { paths: relink.plan.paths_to_update ?? 0, tracks: relink.plan.tracks, skipped: relink.plan.skipped_count }) : t('storageLocations.relinkNothing') }}
              </p>
              <button type="button" class="accent-gradient mt-2 rounded-lg px-3 py-1.5 font-semibold text-white disabled:opacity-40" :disabled="!(relink.plan.paths_to_update ?? 0)" @click="startRelink">{{ t('storageLocations.relinkStart') }}</button>
            </template>
            <p v-if="(relink?.phase === 'done' || relink?.phase === 'failed') && relink.message" :role="relink.phase === 'failed' ? 'alert' : 'status'" class="text-text">{{ relink.message }}</p>
          </div>

          <!-- the Change control -->
          <div class="mt-3">
            <p v-if="isLockedByEnv(r)" class="mb-2 text-xs text-text-dim">{{ t('storageLocations.lockedByEnv', { name: r.env_var ?? '' }) }}</p>
            <button
              v-if="editing !== r.role"
              type="button"
              class="rounded-lg border border-border px-3 py-1.5 text-xs text-text hover:bg-panel-2 disabled:opacity-40"
              :aria-label="`${t('storageLocations.change')}: ${roleName(r.role)}`"
              :disabled="isLockedByEnv(r)"
              @click="openChange(r)"
            >{{ t('storageLocations.change') }}</button>

            <form v-else class="mt-2 space-y-3 rounded-lg border border-border bg-panel-2/40 p-3" @submit.prevent="check">
              <p :id="`storage-form-${r.role}`" class="text-sm font-medium text-text">{{ t('storageLocations.changeHeading', { name: roleName(r.role) }) }}</p>
              <div class="flex flex-wrap items-end gap-2">
                <div class="min-w-0 flex-1 space-y-1">
                  <label :for="`storage-path-${r.role}`" class="block text-xs text-text-dim">{{ t('storageLocations.pathLabel') }}</label>
                  <input
                    :id="`storage-path-${r.role}`"
                    v-model="draft"
                    type="text"
                    autocomplete="off"
                    spellcheck="false"
                    :aria-describedby="`storage-hint-${r.role}`"
                    class="w-full rounded-lg border border-border bg-panel px-2.5 py-1.5 font-mono text-sm text-text"
                    @input="checked = null"
                  />
                  <p :id="`storage-hint-${r.role}`" class="text-xs text-text-dim">{{ t('storageLocations.pathHint') }}</p>
                </div>
                <button v-if="bridge" type="button" class="rounded-lg border border-border px-3 py-1.5 text-xs text-text hover:bg-panel" @click="browse">{{ t('storageLocations.browse') }}</button>
                <button v-if="r.source !== 'default'" type="button" class="rounded-lg border border-border px-3 py-1.5 text-xs text-text hover:bg-panel" :disabled="checking || saving" @click="useDefault">{{ t('storageLocations.useDefaultButton') }}</button>
              </div>

              <div class="flex flex-wrap items-center gap-2">
                <button type="submit" class="rounded-lg border border-border px-3 py-1.5 text-xs text-text hover:bg-panel disabled:opacity-40" :disabled="checking || saving">
                  {{ checking ? t('storageLocations.checking') : t('storageLocations.check') }}
                </button>
                <button type="button" class="accent-gradient rounded-lg px-3 py-1.5 text-xs font-semibold text-white disabled:opacity-40" :disabled="!draftChecked || saving" @click="save">
                  {{ saving ? t('storageLocations.saving') : t('storageLocations.save') }}
                </button>
                <button type="button" class="rounded-lg px-3 py-1.5 text-xs text-text-dim hover:text-text" :disabled="saving" @click="closeChange">{{ t('storageLocations.cancel') }}</button>
              </div>

              <p v-if="formError" role="alert" class="rounded-lg bg-status-failed/10 p-2 text-xs text-status-failed">{{ formError }}</p>
              <div v-else-if="draftChecked && checked">
                <p role="status" class="text-xs text-status-done">{{ t('storageLocations.checkNeedsSave') }}</p>
                <ul v-if="checked.warnings.length" class="mt-1 space-y-1 text-xs text-status-queued" :aria-label="t('storageLocations.warningsTitle')">
                  <li v-for="w in checked.warnings" :key="w">{{ w }}</li>
                </ul>
              </div>
            </form>
          </div>
        </li>
      </ul>

      <!-- the change history -->
      <section v-if="state" class="mt-6" aria-labelledby="storage-audit-heading">
        <h3 id="storage-audit-heading" class="text-sm font-medium text-text">{{ t('storageLocations.audit.title') }}</h3>
        <p class="mt-0.5 text-xs text-text-dim">{{ t('storageLocations.audit.lead') }}</p>
        <p v-if="auditError" role="alert" class="mt-2 text-xs text-status-failed">{{ auditError }}</p>
        <p v-else-if="!audit.length" class="mt-2 text-xs text-text-dim">{{ t('storageLocations.audit.empty') }}</p>
        <ol v-else class="mt-2 divide-y divide-border rounded-lg border border-border text-xs">
          <li v-for="e in audit" :key="e.id" class="flex flex-wrap items-baseline justify-between gap-2 px-3 py-2">
            <span class="text-text">{{ auditEventText(e) }}<template v-if="roleLabelOf(e.role)"> · {{ roleLabelOf(e.role) }}</template></span>
            <time :datetime="e.ts" class="tabular-nums text-text-dim">{{ auditTime(e.ts) }}</time>
          </li>
        </ol>
      </section>
    </div>
  </section>
</template>
