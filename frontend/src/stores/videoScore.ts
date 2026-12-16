import { acceptHMRUpdate, defineStore } from 'pinia'
import * as api from '../api/videoScore.ts'
import type {
  Attestation, Capabilities, CueSheet, CueSheetOp, ExportRequest, Mode, ProjectSettings, ScoreProject, ScenesResponse,
  SyncReport, Take, VideoAsset, IntensityCurve, RevisionState,
} from '../api/videoScore.ts'
import { errorKey, isStaleRevision, sortedCues } from '../components/score/studio/studioMath.ts'

const POLL_MS = 1500

/** What the rights prompt is waiting for: the action resumes once the user has attested. */
export type AttestFor = 'upload' | 'generate' | 'export'

export interface UiError { code: string; key: string; message: string; hint: string }

export interface ExportState {
  jobId: string | number | null
  status: 'idle' | 'running' | 'done' | 'failed'
  artifactIds: string[]
  error: string | null
}

type Pending = { kind: AttestFor; run: () => Promise<void> }

function toUiError(e: unknown): UiError {
  if (e instanceof api.VsError) return { code: e.code, key: errorKey(e.code), message: e.message, hint: e.hint }
  return { code: 'GENERIC', key: 'generic', message: e instanceof Error ? e.message : String(e), hint: '' }
}

/** Score Studio state. The server owns the project and the cue sheet: every edit is sent as ops and the answer replaces
 *  the local copy. Nothing here is invented: with no backend the store holds `backend = 'unavailable'` and no data. */
export const useVideoScoreStore = defineStore('videoScore', {
  state: () => ({
    backend: 'unknown' as 'unknown' | 'ok' | 'unavailable',
    capabilities: null as Capabilities | null,
    asset: null as VideoAsset | null,
    scenes: null as ScenesResponse | null,
    project: null as ScoreProject | null,
    projects: [] as ScoreProject[],
    cuesheet: null as CueSheet | null,
    revisionId: null as string | null,
    targetCurve: null as IntensityCurve | null,
    takes: [] as Take[],
    syncReport: null as SyncReport | null,
    mode: 'emotional' as Mode,
    useVlm: false,
    attestation: null as Attestation | null,
    attestFor: null as AttestFor | null,
    pending: null as Pending | null,
    selectedCueId: null as string | null,
    playheadUs: 0,
    canUndo: false,
    redoAvailable: false,
    busy: '' as '' | 'upload' | 'ingest' | 'analyze' | 'draft' | 'edit' | 'generate' | 'export' | 'load',
    error: null as UiError | null,
    notice: '' as '' | 'stale',
    exportState: { jobId: null, status: 'idle', artifactIds: [], error: null } as ExportState,
    _timer: null as ReturnType<typeof setTimeout> | null,
    _jobTimer: null as ReturnType<typeof setTimeout> | null,
    _jobs: new Set<string>(),
  }),
  getters: {
    attested: (s): boolean => s.attestation?.owns_or_licensed === true,
    cues: (s) => (s.cuesheet ? sortedCues(s.cuesheet) : []),
    selectedCue: (s) => s.cuesheet?.cues.find((c) => c.id === s.selectedCueId) ?? null,
    takesOf: (s) => (cueId: string): Take[] => s.takes.filter((t) => t.cue_id === cueId),
    generating: (s): boolean => !!s.cuesheet?.cues.some((c) => c.gen_status === 'queued'),
    durationUs: (s): number => s.cuesheet?.duration_us || s.asset?.duration_us || 0,
    /** Encoder availability as REPORTED. Unknown is not "available": the export panel says so. */
    encoderState: (s) => (fmt: 'wav' | 'mp3' | 'flac'): 'yes' | 'no' | 'unknown' => {
      const v = s.capabilities?.encoders?.[fmt]
      return v === true ? 'yes' : v === false ? 'no' : 'unknown'
    },
  },
  actions: {
    fail(e: unknown): UiError {
      const err = toUiError(e)
      this.error = err
      if (err.code === 'UNAVAILABLE' || err.code === 'NETWORK') this.backend = 'unavailable'
      return err
    },
    clearError() { this.error = null },

    /** Ask the backend what it can do. A failure leaves the studio in an explicit "unavailable" state. */
    async init() {
      this.error = null
      try {
        this.capabilities = await api.getStatus()
        this.backend = 'ok'
      } catch (e) {
        this.capabilities = null
        this.fail(e)
        this.backend = 'unavailable'
      }
    },

    async fetchProjects() {
      try { this.projects = await api.listProjects() } catch (e) { this.projects = []; this.fail(e) }
    },

    // ---- rights ----
    /** Run `run` now when attested, else open the prompt and run it after the user confirms. */
    async gate(kind: AttestFor, run: () => Promise<void>): Promise<boolean> {
      if (this.attested) { await run(); return true }
      this.pending = { kind, run }
      this.attestFor = kind
      return false
    },
    async confirmAttestation(a: { thirdPartyMusicPresent: boolean; allowReferenceAudio: boolean; thirdPartyMusicLicensed: boolean }) {
      this.attestation = {
        schema_version: 1,
        owns_or_licensed: true,
        third_party_music_present: a.thirdPartyMusicPresent,
        allow_reference_audio: a.allowReferenceAudio,
        third_party_music_licensed: a.thirdPartyMusicLicensed,
      }
      const p = this.pending
      this.pending = null
      this.attestFor = null
      if (p) await p.run()
    },
    cancelAttestation() { this.pending = null; this.attestFor = null },

    // ---- import ----
    async importVideo(file: File): Promise<boolean> {
      return this.gate('upload', () => this._upload(file))
    },
    async _upload(file: File) {
      if (!this.attestation) return
      this.error = null
      this.busy = 'upload'
      try {
        const res = await api.uploadAsset(file, this.attestation, newKey())
        this.asset = null; this.scenes = null; this.project = null; this.cuesheet = null; this.takes = []; this.syncReport = null
        this.targetCurve = null; this.revisionId = null; this.selectedCueId = null
        this.busy = 'ingest'
        await this._awaitAsset(res.asset_id)
        if ((this.asset as VideoAsset | null)?.status !== 'ready') return
        this.busy = 'analyze'
        await api.analyzeAsset(res.asset_id, { vlm: this.useVlm && this.capabilities?.vlm_available === true, vlm_frames_per_scene: 1 })
        await this._awaitScenes(res.asset_id)
        const project = await api.createProject({ asset_id: res.asset_id, name: file.name.replace(/\.[^.]+$/, '').slice(0, 200) || 'Score', mode: this.mode, settings: {} })
        await this.loadProject(project.id)
      } catch (e) {
        this.fail(e)
      } finally {
        this.busy = ''
      }
    },
    /** Poll the asset until ready or failed (the ingest job runs in the backend queue). */
    async _awaitAsset(id: string) {
      for (let i = 0; i < 600; i++) {
        this.asset = await api.getAsset(id)
        if (this.asset.status === 'ready') return
        if (this.asset.status === 'failed' || this.asset.status === 'deleted') {
          this.error = { code: 'UNSUPPORTED_MEDIA', key: 'unsupported', message: '', hint: '' }
          return
        }
        await sleep(POLL_MS)
      }
      this.error = { code: 'ANALYSIS_FAILED', key: 'analysis', message: '', hint: '' }
    },
    async _awaitScenes(id: string) {
      for (let i = 0; i < 1200; i++) {
        try {
          const s = await api.getScenes(id)
          if (s.scenes.length > 0) { this.scenes = s; return }
        } catch (e) {
          if (!(e instanceof api.VsError) || ![404, 409, 425].includes(e.status)) throw e
        }
        await sleep(POLL_MS)
      }
      throw new api.VsError('ANALYSIS_FAILED', 'Scene analysis did not finish.', 0)
    },

    async loadProject(id: string) {
      this.busy = 'load'
      try {
        this.applyState(await api.getProject(id))
        if (!this.asset || this.asset.id !== this.project!.video_id) this.asset = await api.getAsset(this.project!.video_id)
        if (!this.scenes) this.scenes = await api.getScenes(this.project!.video_id)
        this.mode = this.project!.mode
        await this.refreshTakes()
        this.schedulePoll()
      } catch (e) {
        this.fail(e)
      } finally {
        if (this.busy === 'load') this.busy = ''
      }
    },
    /** Take the answer of the backend as the truth. Revision answers carry no project row: the held one is kept. */
    applyState(s: RevisionState & { project?: ScoreProject }) {
      if (s.project) this.project = s.project
      this.cuesheet = s.cuesheet
      this.revisionId = s.revisionId
      this.targetCurve = s.targetCurve
      this.canUndo = s.canUndo
      this.redoAvailable = s.canRedo
      if (this.selectedCueId && !s.cuesheet.cues.some((c) => c.id === this.selectedCueId)) this.selectedCueId = null
    },
    async refreshTakes() {
      if (!this.project) return
      try { this.takes = await api.listTakes(this.project.id) } catch (e) {
        // A failing takes list is reported, not hidden.
        this.takes = []
        this.fail(e)
      }
    },

    select(cueId: string | null) { this.selectedCueId = cueId },
    setPlayhead(us: number) { this.playheadUs = Math.max(0, Math.round(us)) },

    // ---- editing ----
    /** Send ops against the revision we hold. A 409 reloads the project and says so instead of overwriting. */
    async edit(ops: CueSheetOp[]): Promise<boolean> {
      if (!this.project) return false
      this.error = null
      this.busy = 'edit'
      try {
        this.applyState(await api.editCuesheet(this.project.id, this.revisionId, ops))
        this.notice = ''
        return true
      } catch (e) {
        if (e instanceof api.VsError && isStaleRevision(e.status)) {
          this.notice = 'stale'
          try { this.applyState(await api.getProject(this.project.id)) } catch (e2) { this.fail(e2) }
        } else this.fail(e)
        return false
      } finally {
        this.busy = ''
      }
    },
    updateCue(cueId: string, patch: Partial<CueSheet['cues'][number]>) { return this.edit([{ op: 'cue.update', cue_id: cueId, fields: patch }]) },
    moveCue(cueId: string, startUs: number, endUs: number) { return this.edit([{ op: 'cue.move', cue_id: cueId, start_us: startUs, end_us: endUs }]) },
    splitCue(cueId: string, atUs: number) { return this.edit([{ op: 'cue.split', cue_id: cueId, at_us: atUs }]) },
    mergeCue(cueId: string, withCueId: string) { return this.edit([{ op: 'cue.merge', cue_id: cueId, with_cue_id: withCueId }]) },
    addCue(startUs: number, endUs: number) { return this.edit([{ op: 'cue.add', start_us: startUs, end_us: endUs }]) },
    deleteCue(cueId: string) { return this.edit([{ op: 'cue.delete', cue_id: cueId }]) },
    addHit(cueId: string, targetUs: number, kind: 'cut' | 'accent' | 'impact' | 'climax' | 'ending' = 'accent') {
      return this.edit([{ op: 'hit.add', hit: { cue_id: cueId, target_us: targetUs, kind, weight: 0.5 } }])
    },
    updateHit(hitId: string, patch: Partial<CueSheet['hit_points'][number]>) { return this.edit([{ op: 'hit.update', hit_id: hitId, fields: patch }]) },
    removeHit(hitId: string) { return this.edit([{ op: 'hit.remove', hit_id: hitId }]) },
    updateSettings(patch: Partial<ProjectSettings>) { return this.edit([{ op: 'settings.update', fields: patch }]) },
    setTargetCurve(values: number[], hz: number) { return this.edit([{ op: 'curve.update', kind: 'target', sample_hz: hz, values }]) },

    async draft(prompt: string, useLlm: boolean) {
      if (!this.project) return
      this.error = null
      this.busy = 'draft'
      try {
        this.applyState(await api.draftCuesheet(this.project.id, { prompt, use_llm: useLlm }))
      } catch (e) { this.fail(e) } finally { this.busy = '' }
    },
    /** The mode is a project attribute (PATCH /projects/{id}), not a cue sheet op: the project keeps its history and the
     *  new draft becomes a revision that undo can step back from. */
    async switchMode(mode: Mode, prompt = '') {
      if (mode === this.mode) return
      if (!this.project) { this.mode = mode; return }
      this.error = null
      this.busy = 'draft'
      try {
        this.project = await api.setProjectMode(this.project.id, mode)
        this.mode = mode
        this.applyState(await api.draftCuesheet(this.project.id, { prompt, use_llm: false }))
        this.syncReport = null
      } catch (e) { this.fail(e) } finally { this.busy = '' }
    },
    async undo() { await this._history(api.undo) },
    async redo() { await this._history(api.redo) },
    async _history(fn: (id: string) => Promise<RevisionState>) {
      if (!this.project) return
      this.error = null
      try {
        this.applyState(await fn(this.project.id))
      } catch (e) { this.fail(e) }
    },

    // ---- generation ----
    async generate(scope: 'all' | 'stale' | 'cues', cueIds?: string[], variants = 2): Promise<boolean> {
      return this.gate('generate', async () => {
        if (!this.project) return
        this.error = null
        this.busy = 'generate'
        try {
          const { job_ids } = await api.generate(this.project.id, { scope, cue_ids: cueIds, variants })
          await this.reload()
          this.watchJobs(job_ids)
          this.schedulePoll()
        } catch (e) { this.fail(e) } finally { this.busy = '' }
      })
    },
    async regenerate(cueId: string, opts: { prompt_override?: string; seed?: number } = {}): Promise<boolean> {
      return this.gate('generate', async () => {
        if (!this.project) return
        this.error = null
        this.busy = 'generate'
        try {
          const { job_id } = await api.regenerateCue(this.project.id, cueId, opts)
          await this.reload()
          this.watchJobs([job_id])
          this.schedulePoll()
        } catch (e) { this.fail(e) } finally { this.busy = '' }
      })
    },
    async chooseTake(takeId: string, cueId: string) {
      if (!this.project) return
      this.error = null
      try { this.applyState(await api.selectTake(this.project.id, takeId, cueId)) } catch (e) { this.fail(e) }
    },
    async reload() {
      if (!this.project) return
      try {
        this.applyState(await api.getProject(this.project.id))
        await this.refreshTakes()
      } catch (e) { this.fail(e) }
    },
    /** The backend runs generation as queue jobs (cue gen_status is not set to "queued"): poll the jobs, then reload the
     *  project and its takes once they finish. Failures reach the user through the job error. */
    watchJobs(ids: Array<string | number>) {
      for (const id of ids) this._jobs.add(String(id))
      if (this._jobTimer) return
      const tick = async () => {
        this._jobTimer = null
        for (const id of [...this._jobs]) {
          try {
            const j = await api.getJob(id)
            if (j.status === 'queued' || j.status === 'running') continue
            this._jobs.delete(id)
            if (j.status === 'failed') this.error = { code: j.error?.code ?? 'GENERIC', key: errorKey(j.error?.code ?? ''), message: j.error?.message ?? '', hint: '' }
          } catch (e) { this._jobs.delete(id); this.fail(e) }
        }
        await this.reload()
        if (this._jobs.size) this._jobTimer = setTimeout(tick, POLL_MS)
      }
      this._jobTimer = setTimeout(tick, POLL_MS)
    },
    /** Poll the project while any cue is queued; stops by itself. */
    schedulePoll() {
      if (this._timer || !this.generating) return
      this._timer = setTimeout(async () => {
        this._timer = null
        await this.reload()
        this.schedulePoll()
      }, POLL_MS)
    },
    stopPolling() {
      if (this._timer) clearTimeout(this._timer)
      if (this._jobTimer) clearTimeout(this._jobTimer)
      this._timer = null; this._jobTimer = null; this._jobs.clear()
    },

    async loadSyncReport() {
      if (!this.project) return
      try { this.syncReport = await api.getSyncReport(this.project.id) } catch (e) { this.syncReport = null; this.fail(e) }
    },

    // ---- export ----
    async exportAll(req: ExportRequest): Promise<boolean> {
      return this.gate('export', async () => {
        if (!this.project) return
        this.error = null
        this.busy = 'export'
        this.exportState = { jobId: null, status: 'running', artifactIds: [], error: null }
        try {
          const { job_id } = await api.startExport(this.project.id, req, newKey())
          this.exportState.jobId = job_id
          for (let i = 0; i < 1200; i++) {
            const j = await api.getExportJob(job_id)
            if (j.status === 'done') { this.exportState = { jobId: job_id, status: 'done', artifactIds: j.artifact_ids, error: null }; return }
            if (j.status === 'failed' || j.status === 'cancelled') { this.exportState = { jobId: job_id, status: 'failed', artifactIds: [], error: j.error ?? null }; return }
            await sleep(POLL_MS)
          }
          this.exportState = { jobId: job_id, status: 'failed', artifactIds: [], error: 'timeout' }
        } catch (e) {
          this.exportState = { jobId: null, status: 'failed', artifactIds: [], error: null }
          this.fail(e)
        } finally { this.busy = '' }
      })
    },
  },
})

const sleep = (ms: number) => new Promise<void>((r) => setTimeout(r, ms))
let keySeq = 0
const newKey = (): string => `vs-${Date.now().toString(36)}-${(keySeq++).toString(36)}`

if (import.meta.hot) {
  import.meta.hot.accept(acceptHMRUpdate(useVideoScoreStore, import.meta.hot))
}
