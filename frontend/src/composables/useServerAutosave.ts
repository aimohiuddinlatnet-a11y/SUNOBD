// Server-side autosave (STU-036): while an open project has unsaved changes a copy goes to the backend every
// AUTOSAVE_EVERY_MS as an "autosave" revision (the saved project itself is untouched). After a crash the editor offers
// the newest autosave that is newer than the saved project, in the same bar as the browser's local copy.
import { onBeforeUnmount, watch } from 'vue'
import { autosaveProject, latestAutosave } from '../api/dataSafety'
import type { RecoveryCopy } from '../audio/timelineMath'

export const AUTOSAVE_EVERY_MS = 15_000

interface EditorLike {
  dirty: boolean
  saving: boolean
  loading: boolean
  projectId: number | null
  projectName: string
  project: unknown
  history: unknown[]
  historyIndex: number
}

export function useServerAutosave(store: EditorLike): { offer: (id: number | null) => Promise<RecoveryCopy | null> } {
  let timer: ReturnType<typeof setTimeout> | null = null
  let last = 0
  async function write(): Promise<void> {
    timer = null
    if (!store.dirty || store.projectId == null || store.saving || store.loading) return
    last = Date.now()
    try { await autosaveProject(store.projectId, store.projectName, store.project) } catch { /* the local copy still stands */ }
  }
  watch(() => [store.dirty, store.history[store.historyIndex], store.projectName], () => {
    if (!store.dirty || timer) return
    timer = setTimeout(() => { void write() }, Math.max(0, AUTOSAVE_EVERY_MS - (Date.now() - last)))
  })
  onBeforeUnmount(() => { if (timer) clearTimeout(timer) })
  return {
    async offer(id) {
      if (id == null) return null
      try {
        const a = await latestAutosave(id)
        return a ? { at: Date.parse(a.created_at) || Date.now(), name: a.name, project: a.data as RecoveryCopy['project'] } : null
      } catch { return null }
    },
  }
}
