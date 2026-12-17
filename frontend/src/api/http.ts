export class ApiError extends Error {
  status: number
  /** The L23 error code ("RIGHTS_REQUIRED", ...) when the backend sent {"error": {"code", "message", "hint"}}. */
  code: string | null
  hint: string | null
  constructor(message: string, status: number, code: string | null = null, hint: string | null = null) {
    super(message)
    this.status = status
    this.code = code
    this.hint = hint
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
    if (typeof data?.error?.message === 'string') return data.error.message
    return JSON.stringify(data)
  } catch {
    return resp.statusText || `HTTP ${resp.status}`
  }
}

export async function apiFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(url, init)
  if (!resp.ok) {
    const meta = await parseErrorMeta(resp)
    throw new ApiError(await parseErrorBody(resp), resp.status, meta.code, meta.hint)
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
