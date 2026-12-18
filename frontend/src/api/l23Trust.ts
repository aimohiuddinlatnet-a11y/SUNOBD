// The ONLY place that knows how the Voice Lab proves to the backend that a decision comes from the trusted desktop UI
// (consent review, challenge verification, activation, export, deletion, private previews). Nothing else in the
// frontend names the header. The backend hands a per-session secret to the served UI (loopback peer + loopback Origin)
// from POST /api/l23/ui-session as {header, secret}; the MCP server never calls that endpoint.

interface Trust { header: string; secret: string }

let cached: Promise<Trust> | null = null

async function loadTrust(): Promise<Trust> {
  // packaged app: the Electron preload hands the window a per-launch token over a private IPC channel (SYS-007)
  const bridge = (window as unknown as { remiqora?: { l23Bootstrap?: () => string } }).remiqora
  const token = bridge?.l23Bootstrap?.() || ''
  const resp = await fetch('/api/l23/ui-session', { method: 'POST', headers: token ? { 'X-L23-Bootstrap': token } : {} })
  if (!resp.ok) throw new Error(`ui-session ${resp.status}`)
  const body = await resp.json() as Partial<Trust>
  if (typeof body.header !== 'string' || typeof body.secret !== 'string' || !body.header || !body.secret) throw new Error('ui-session: bad answer')
  return { header: body.header, secret: body.secret }
}

/** Headers to merge into a request that needs the trusted-UI approval. Throws when the backend refuses the bootstrap. */
export async function trustHeaders(): Promise<Record<string, string>> {
  cached ??= loadTrust()
  try {
    const t = await cached
    return { [t.header]: t.secret }
  } catch (e) {
    cached = null
    throw e
  }
}

/** Forget the cached secret (after a 403, or when the backend restarted). */
export function resetTrust(): void {
  cached = null
}
