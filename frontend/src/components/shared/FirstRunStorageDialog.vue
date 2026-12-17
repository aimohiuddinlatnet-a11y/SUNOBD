<script setup lang="ts">
// NOT MOUNTED in the app any more (F10): in the packaged app the Electron setup screen (desktop/renderer/app.js) owns the
// first-run storage step and runs BEFORE the backend starts, because the bridge reports editable=false once the backend
// is up, so this dialog could never appear there. Kept (with its spec) as a tested fallback for a future web-only host;
// after setup, locations are changed in Settings > Storage locations.
// The desktop's first-run storage step: where the app keeps its eight kinds of data. Shown only when the Electron bridge
// says the choice is still editable (before the backend runs). In the browser or in dev there is no bridge: nothing is
// shown and nothing is called. "Use the default folders" and "Continue" both save through the bridge (set), which
// validates every choice first and writes nothing when one is refused. Later changes are made in Settings.
import { onMounted, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { useDialogA11y } from '../../composables/useDialogA11y'
import { STORAGE_ROLES, desktopStorage, refusalKey } from '../../api/storage'
import type { StorageRole } from '../../api/storage'

const { t } = useI18n()
const bridge = desktopStorage()
const open = ref(false)
const busy = ref(false)
/** The default folders the app would use (from the bridge); a role not chosen shows this. */
const current = ref<Partial<Record<string, string>>>({})
/** What the user picked: a folder, or null for the default. A role not in here is left as it is. */
const picked = ref<Partial<Record<StorageRole, string | null>>>({})
/** The refusal of a role (or the busy message under '_'), in words. */
const errors = ref<Partial<Record<string, string>>>({})
const dialogEl = ref<HTMLElement | null>(null)

// Escape does nothing here: the step ends with a choice (the defaults or the picked folders).
const { onKeydown } = useDialogA11y(dialogEl, () => open.value, () => undefined)

const roleName = (r: StorageRole) => t(`storageLocations.roles.${r}.name`)

/** The folder a role would use now: the pick, the default (null), or the folder the bridge reports. */
function shownFolder(r: StorageRole): string {
  const p = picked.value[r]
  if (p === null) return t('storageLocations.firstRun.defaultFolder')
  if (typeof p === 'string') return p
  return current.value[r] ?? t('storageLocations.firstRun.defaultFolder')
}

async function chooseFolder(r: StorageRole) {
  if (!bridge || busy.value) return
  const dir = await bridge.choose()
  if (!dir) return
  picked.value = { ...picked.value, [r]: dir }
  delete errors.value[r]
}

function useDefault(r: StorageRole) {
  picked.value = { ...picked.value, [r]: null }
  delete errors.value[r]
}

/** Saves with no picks: the default folders. */
function acceptDefaults() {
  picked.value = {}
  void save()
}

/** Saves the picks (none = the defaults) and closes the step when every choice passed. */
async function save() {
  if (!bridge || busy.value) return
  busy.value = true
  errors.value = {}
  try {
    const res = await bridge.set({ ...picked.value })
    if (res.ok) {
      open.value = false
      return
    }
    const next: Partial<Record<string, string>> = {}
    for (const [role, code] of Object.entries(res.errors)) {
      next[role] = role === '_' ? t('storageLocations.firstRun.busy') : t(refusalKey(code))
    }
    errors.value = next
  } catch {
    errors.value = { _: t(refusalKey('http_error')) }
  } finally {
    busy.value = false
  }
}

onMounted(async () => {
  if (!bridge) return
  try {
    const s = await bridge.get()
    if (!s.editable) return
    current.value = s.locations ?? {}
    open.value = true
  } catch {
    // no bridge answer: skip the step silently, the defaults apply
  }
})
</script>

<template>
  <Teleport to="body">
    <div v-if="open" class="fixed inset-0 z-50 flex items-start justify-center overflow-y-auto bg-[var(--scrim)] p-4 sm:items-center">
      <form
        ref="dialogEl"
        role="dialog"
        aria-modal="true"
        aria-labelledby="first-run-storage-title"
        aria-describedby="first-run-storage-lead"
        class="my-8 w-full max-w-2xl space-y-4 rounded-xl border border-border bg-panel p-5 shadow-2xl"
        @keydown="onKeydown"
        @submit.prevent="save"
      >
        <h2 id="first-run-storage-title" class="text-lg font-semibold text-text">{{ t('storageLocations.firstRun.title') }}</h2>
        <p id="first-run-storage-lead" class="text-sm leading-relaxed text-text-dim">{{ t('storageLocations.firstRun.lead') }}</p>

        <ul class="divide-y divide-border rounded-lg border border-border" :aria-label="t('storageLocations.title')">
          <li v-for="r in STORAGE_ROLES" :key="r" class="space-y-1.5 px-3 py-2.5">
            <div class="flex flex-wrap items-center justify-between gap-2">
              <span :id="`first-run-role-${r}`" class="text-sm font-medium text-text">{{ roleName(r) }}</span>
              <div class="flex flex-wrap gap-2">
                <button
                  type="button"
                  class="rounded-lg border border-border px-2.5 py-1 text-xs text-text hover:bg-panel-2 disabled:opacity-40"
                  :aria-label="`${t('storageLocations.firstRun.choose')}: ${roleName(r)}`"
                  :disabled="busy"
                  @click="chooseFolder(r)"
                >{{ t('storageLocations.firstRun.choose') }}</button>
                <button
                  v-if="picked[r] !== undefined && picked[r] !== null"
                  type="button"
                  class="rounded-lg px-2.5 py-1 text-xs text-text-dim hover:text-text disabled:opacity-40"
                  :aria-label="`${t('storageLocations.firstRun.useDefault')}: ${roleName(r)}`"
                  :disabled="busy"
                  @click="useDefault(r)"
                >{{ t('storageLocations.firstRun.useDefault') }}</button>
              </div>
            </div>
            <p class="break-all font-mono text-xs text-text-dim" :aria-labelledby="`first-run-role-${r}`">{{ shownFolder(r) }}</p>
            <p v-if="errors[r]" role="alert" class="text-xs text-status-failed">{{ errors[r] }}</p>
          </li>
        </ul>

        <p v-if="errors._" role="alert" class="text-xs text-status-failed">{{ errors._ }}</p>
        <p class="text-xs leading-relaxed text-text-dim">{{ t('storageLocations.firstRun.later') }}</p>

        <div class="flex flex-wrap justify-end gap-2">
          <button
            type="button"
            class="rounded-lg border border-border px-4 py-2 text-sm text-text hover:bg-panel-2 disabled:opacity-50"
            :disabled="busy"
            @click="acceptDefaults"
          >{{ t('storageLocations.firstRun.accept') }}</button>
          <button
            type="submit"
            class="accent-gradient rounded-lg px-4 py-2 text-sm font-medium text-white disabled:opacity-50"
            :disabled="busy"
          >{{ t('storageLocations.firstRun.continue') }}</button>
        </div>
      </form>
    </div>
  </Teleport>
</template>
