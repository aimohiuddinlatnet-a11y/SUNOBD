/**
 * The editor's side of the assistant inbox (backend/app/assistant_inbox.py): a plan queued by the user's own Claude client
 * becomes the SAME Plan as a typed request (validateOps -> dry run on a copy -> hash bound to the project revision) and waits
 * for the human's Confirm. Nothing here applies anything. Natural-language interpretation happened in the user's Claude client,
 * outside this app; this app calls no language model.
 */
import type { TimelineProject } from '../timelineTypes'
import { PlanError, buildPlan, projectRevision } from './assistantOps.ts'
import type { AssistantDeps, Plan } from './assistantOps.ts'

export interface InboxEntry { id: string; summary: string; ops: unknown; base_revision: string | null }
export type Received =
  | { kind: 'plan'; plan: Plan }
  | { kind: 'refused'; resolution: 'stale' | 'invalid'; code: string; detail: string }

/** The project outline reported to the backend: the revision always; names and ids only when the user shares the outline. */
export async function buildContext(p: TimelineProject, shareOutline: boolean) {
  const label = (v: unknown): string => (typeof v === 'string' ? v.slice(0, 60) : '')
  const clipEnd = (start: number, trimStart: number, trimEnd: number): number => start + Math.max(0, trimEnd - trimStart)
  return {
    revision: await projectRevision(p),
    share_outline: shareOutline,
    bpm: p.bpm,
    clip_count: p.lanes.reduce((n, l) => n + l.clips.length, 0),
    lanes: shareOutline ? p.lanes.map((l) => ({
      id: l.id, name: label(l.name),
      clips: l.clips.map((c) => ({ id: c.id, label: label(c.sourceLabel), start: c.timelineStart, end: clipEnd(c.timelineStart, c.trimStart, c.trimEnd) })),
    })) : p.lanes.map((l) => ({ id: l.id, name: '', clips: [] })),
    buses: shareOutline ? (p.proMix?.buses ?? []).map((b) => ({ id: b.id, name: label(b.name) })) : [],
  }
}

/**
 * Turns a queued entry into a pending plan, or says why it was refused. The base revision (when the client gave one) must be
 * the project as it is NOW; the plan then binds the same revision again, so Confirm re-checks it against the live project.
 */
export async function receiveEntry(entry: InboxEntry, project: TimelineProject, deps: AssistantDeps): Promise<Received> {
  try {
    if (entry.base_revision && entry.base_revision !== (await projectRevision(project))) {
      return { kind: 'refused', resolution: 'stale', code: 'STALE_REVISION', detail: 'the project changed after the Claude client read its revision' }
    }
    const plan = await buildPlan(project, entry.ops, deps)
    plan.source = 'claude'
    plan.inboxId = entry.id
    plan.summary = (entry.summary || '').slice(0, 300)
    return { kind: 'plan', plan }
  } catch (e) {
    const code = e instanceof PlanError ? e.code : 'ERROR'
    return { kind: 'refused', resolution: code === 'STALE_REVISION' ? 'stale' : 'invalid', code, detail: e instanceof Error ? e.message : String(e) }
  }
}
