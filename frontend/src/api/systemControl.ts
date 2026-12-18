// Offline mode, GPU detection/selection and the verified model packs (backend: egress.py, gpu_compat.py, model_manager.py).
// The three state-changing calls prove they come from the app window with the per-session header (l23Trust.ts).
import { apiFetch } from './http'
import { trustHeaders } from './l23Trust'

export interface OfflineStatus {
  offline: boolean
  blocked_count: number
  recent_blocked: { kind: string; target: string; at: string }[]
  allowed: string[]
}
export interface GpuAssessment { supported: boolean; message: string; refusal: string | null; cpu_fallback: boolean; probe_status: string }
export interface GpuRow { index: string; name: string; uuid: string; compute_cap: string; vram_mib: number | null; driver: string; assessment: GpuAssessment }
export interface GpuReport { detected: boolean; gpus: GpuRow[]; preference: string; fallback?: string; active_fallbacks?: Record<string, { wanted: string; used: string; reason: string }>; message?: string; any_supported?: boolean }
export interface PackFile { path: string; download_bytes: number; expanded_bytes: number; actual_bytes: number; optional: boolean }
export interface PackProgress { status?: string; bytes_done?: number; bytes_total?: number; error?: string | null }
export interface ModelPack {
  id: string; title: string; repo: string; revision: string; licence: string; licence_url: string | null; target: string
  required_bytes: number; total_bytes: number; installed: boolean; files: PackFile[]; status: string; progress: PackProgress
}

const J = { 'Content-Type': 'application/json' }

export const getOffline = () => apiFetch<OfflineStatus>('/api/system/offline')
export async function setOffline(offline: boolean): Promise<OfflineStatus> {
  return apiFetch<OfflineStatus>('/api/system/offline', { method: 'PUT', headers: { ...J, ...(await trustHeaders()) }, body: JSON.stringify({ offline }) })
}
export const getGpus = () => apiFetch<GpuReport>('/api/system/gpus')
export async function setGpuDevice(device: string, fallback?: string): Promise<{ ok: boolean; device: string; fallback?: string; restart_required: boolean }> {
  return apiFetch('/api/system/gpu-device', { method: 'PUT', headers: { ...J, ...(await trustHeaders()) }, body: JSON.stringify(fallback === undefined ? { device } : { device, fallback }) })
}
export const getModelPacks = () => apiFetch<{ offline: boolean; packs: ModelPack[] }>('/api/model-packs')
export async function installPack(id: string, approvedBy: string): Promise<PackProgress> {
  return apiFetch(`/api/model-packs/${id}/install`, { method: 'POST', headers: { ...J, ...(await trustHeaders()) }, body: JSON.stringify({ approved_by: approvedBy }) })
}
export async function packAction(id: string, action: 'pause' | 'cancel' | 'rollback'): Promise<unknown> {
  return apiFetch(`/api/model-packs/${id}/${action}`, { method: 'POST', headers: await trustHeaders() })
}
