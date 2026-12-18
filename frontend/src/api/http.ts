export class ApiError extends Error {
  status: number
  /** The L23 error code ("RIGHTS_REQUIRED", ...) when the backend sent {"error": {"code", "message", "hint"}}. */
  code: string | null
  hint: string | null
  /** The backend's own wording, kept when `message` was replaced by a plain-language text (rights refusals). */
  raw: string
  constructor(message: string, status: number, code: string | null = null, hint: string | null = null) {
    super(message)
    this.status = status
    this.code = code
    this.hint = hint
    this.raw = message
    this.name = 'ApiError'
  }
}

/** The L23 wire error {"error": {"code", "message", "hint"}} of a failed response, if it has that shape. */
async function parseErrorMeta(resp: Response): Promise<{ code: string | null; hint: string | null }> {
  try {
    const e = (await resp.clone().json())?.error
    if (e && typeof e === 'object') return { code: typeof e.code === 'string' ? e.code : null, hint: typeof e.hint === 'string' ? e.hint : null }
  } catch {
    // not JSON
  }
  return { code: null, hint: null }
}

async function parseErrorBody(resp: Response): Promise<string> {
  try {
    const data = await resp.clone().json()
    if (typeof data?.error === 'string') return data.error
    if (typeof data?.detail === 'string') return data.detail
    if (typeof data?.detail?.message === 'string') return data.detail.message
    if (typeof data?.error?.message === 'string') return data.error.message
    return JSON.stringify(data)
  } catch {
    return resp.statusText || `HTTP ${resp.status}`
  }
}

/** Plain-language text for the two source-rights refusals (never the raw code); null for any other error. */
async function rightsMessage(status: number, code: string | null): Promise<string | null> {
  if (status !== 403 || (code !== 'RIGHTS_REQUIRED' && code !== 'CONSENT_REVOKED')) return null
  try {
    const { i18n } = await import('../i18n') // late: the language module touches the document
    return String(i18n.global.t(code === 'RIGHTS_REQUIRED' ? 'sourceRights.refused' : 'sourceRights.revoked'))
  } catch {
    return null
  }
}

export async function apiFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(url, init)
  if (!resp.ok) {
    const meta = await parseErrorMeta(resp)
    const raw = await parseErrorBody(resp)
    const err = new ApiError((await rightsMessage(resp.status, meta.code)) ?? raw, resp.status, meta.code, meta.hint)
    err.raw = raw
    throw err
  }
  const text = await resp.text()
  return (text ? JSON.parse(text) : undefined) as T
}

export function apiJson<T>(url: string, body: unknown, method = 'POST'): Promise<T> {
  return apiFetch<T>(url, {
    method,
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
}

/** True when the request failed because the backing model process isn't running. */
export function isModelInactive(err: unknown): boolean {
  return err instanceof ApiError && err.status === 503
}
