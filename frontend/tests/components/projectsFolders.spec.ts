// Folders on the editor's projects page (LIB-003): create / rename / delete, filing a project, the filter chips.
// The backend is a fetch stub with the wire shapes of /api/folders and /api/projects.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { flushPromises } from '@vue/test-utils'
import ProjectsListPage from '../../src/views/editor/ProjectsListPage.vue'
import { mountWith } from './helpers'

const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } })
let folders: { id: number; name: string; parent_id: number | null; created_at: string }[]
let projects: { id: number; name: string; created_at: string; updated_at: string; folder_id: number | null }[]
let calls: { url: string; method: string; body: any }[]

beforeEach(() => {
  calls = []
  folders = [{ id: 1, name: 'Sketches', parent_id: null, created_at: 'x' }]
  projects = [
    { id: 10, name: 'Alpha', created_at: 'x', updated_at: '2026-01-01T00:00:00Z', folder_id: 1 },
    { id: 11, name: 'Beta', created_at: 'x', updated_at: '2026-01-01T00:00:00Z', folder_id: null },
  ]
  vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
    const method = init?.method ?? 'GET'
    const body = init?.body ? JSON.parse(init.body as string) : undefined
    calls.push({ url, method, body })
    if (url === '/api/folders' && method === 'GET') return json({ data: folders })
    if (url === '/api/folders' && method === 'POST') { const f = { id: 2, name: body.name, parent_id: null, created_at: 'y' }; folders.push(f); return json(f) }
    if (/^\/api\/folders\/\d+$/.test(url) && method === 'PUT') { folders[0].name = body.name; return json(folders[0]) }
    if (/^\/api\/folders\/\d+$/.test(url) && method === 'DELETE') { folders = []; projects.forEach((p) => { p.folder_id = null }); return json({ deleted: true }) }
    if (/\/folder$/.test(url) && method === 'PUT') { projects[1].folder_id = body.folder_id; return json({ ok: true }) }
    if (url === '/api/projects') return json({ data: projects })
    if (/^\/api\/projects\/\d+$/.test(url)) return json({ ...projects[0], data: { bpm: 120, lanes: [] } })
    return json({})
  }))
})
afterEach(() => { vi.unstubAllGlobals(); document.body.innerHTML = '' })

describe('ProjectsListPage folders', () => {
  it('filters by folder, files a project, renames and deletes a folder', async () => {
    const w = mountWith(ProjectsListPage)
    await flushPromises()
    expect(w.findAll('[data-testid=project-card]')).toHaveLength(2)
    await w.find('[data-testid=folder-filter]').trigger('click')
    expect(w.findAll('[data-testid=project-card]')).toHaveLength(1)
    expect(w.find('[data-testid=project-card]').text()).toContain('Alpha')
    await w.find('[data-testid=folder-filter-top]').trigger('click')
    expect(w.find('[data-testid=project-card]').text()).toContain('Beta')
    await w.find('[data-testid=folder-filter-all]').trigger('click')
    // file Beta into the folder
    const sel = w.findAll('[data-testid=card-folder]')[1]
    await sel.setValue('1'); await flushPromises()
    expect(calls.some((c) => c.method === 'PUT' && c.url === '/api/projects/11/folder' && c.body.folder_id === 1)).toBe(true)
    // new folder
    await w.find('[data-testid=folder-name]').setValue('Finals')
    await w.find('[data-testid=folder-add]').trigger('click'); await flushPromises()
    expect(calls.some((c) => c.method === 'POST' && c.url === '/api/folders' && c.body.name === 'Finals')).toBe(true)
    expect(w.findAll('[data-testid=folder-chip]')).toHaveLength(2)
    // rename
    await w.find('[data-testid=folder-rename]').trigger('click')
    await w.find('[data-testid=folder-rename-input]').setValue('Drafts')
    await w.find('[data-testid=folder-rename-save]').trigger('click'); await flushPromises()
    expect(calls.some((c) => c.method === 'PUT' && c.url === '/api/folders/1' && c.body.name === 'Drafts')).toBe(true)
    // delete: the projects stay listed
    await w.find('[data-testid=folder-delete]').trigger('click'); await flushPromises()
    expect(calls.some((c) => c.method === 'DELETE' && c.url === '/api/folders/1')).toBe(true)
    expect(w.findAll('[data-testid=project-card]')).toHaveLength(2)
  })
})
