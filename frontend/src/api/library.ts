// Library search on the backend (GET /api/library/search): every word of the query must match the title, model,
// tags or lyrics of a track (case-insensitive), newest first, paged with limit/offset.
import { apiFetch } from './http'
import type { SavedTrack } from './tracks'

export interface LibrarySearchPage {
  data: SavedTrack[]
  total: number
  offset: number
  limit: number
  next_offset: number | null
}

export function searchLibraryPage(q: string, offset = 0, limit = 200): Promise<LibrarySearchPage> {
  return apiFetch<LibrarySearchPage>(`/api/library/search?q=${encodeURIComponent(q)}&limit=${limit}&offset=${offset}`)
}

/** The ids of every track that matches, read page by page (at most `maxPages` pages). */
export async function searchLibraryIds(q: string, maxPages = 25): Promise<Set<number>> {
  const ids = new Set<number>()
  let offset: number | null = 0
  for (let page = 0; offset !== null && page < maxPages; page++) {
    const res: LibrarySearchPage = await searchLibraryPage(q, offset)
    for (const t of res.data) ids.add(t.id)
    offset = res.next_offset
  }
  return ids
}
