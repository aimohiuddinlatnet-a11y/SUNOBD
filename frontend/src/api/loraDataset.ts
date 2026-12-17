import { apiFetch } from './http'
import { withAudioRights } from '../composables/useSourceRights'

/** One attestation covers uploading the dataset, scanning it and training from it (same session, same person). */
export const LORA_RIGHTS_KEY = 'lora-training'

export interface UploadDatasetFilesResponse {
  audio_dir: string
  saved: string[]
  skipped: string[]
}

export async function uploadDatasetFiles(datasetName: string, files: File[]): Promise<UploadDatasetFilesResponse> {
  const form = new FormData()
  form.append('dataset_name', datasetName)
  for (const f of files) form.append('files', f, f.name)
  return withAudioRights({ key: LORA_RIGHTS_KEY, subject: datasetName, use: 'training' }, (headers) =>
    apiFetch<UploadDatasetFilesResponse>('/api/lora-dataset/upload', {
      method: 'POST',
      body: form,
      headers,
    }))
}
