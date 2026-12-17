'use strict';
// First-run CUDA / Blackwell (sm_120) probe. After the ACE-Step environment is created, a tiny torch CUDA kernel is
// run in THAT environment's Python and the result is judged here. There is no silent fallback: when the installed
// torch build does not contain machine code for the GPU's architecture (for an RTX 5090: sm_120) the GPU engines are
// blocked with a clear message instead of running slowly through PTX JIT or on the CPU.
//
// CLI (the real command line, run by the app after the ACE-Step environment exists; also usable by hand):
//   node src/bootstrap/probe.js <path-to-the-ACE-Step-venv-python>
// which runs:  <python> -I -c "<PROBE_SCRIPT>"   and prints the verdict as JSON (exit 0 ok, 2 blocked, 3 error).
const { execFile } = require('node:child_process');
const fsp = require('node:fs/promises');
const path = require('node:path');

/** Python run inside the environment. Prints exactly one JSON line. Never imports anything but torch. */
const PROBE_SCRIPT = `
import json, sys
out = {"python": sys.version.split()[0]}
try:
    import torch
    out["torch"] = torch.__version__
    out["torch_cuda"] = torch.version.cuda
    out["cuda_available"] = bool(torch.cuda.is_available())
    out["arch_list"] = list(torch.cuda.get_arch_list()) if out["torch_cuda"] else []
    if out["cuda_available"]:
        p = torch.cuda.get_device_properties(0)
        cap = torch.cuda.get_device_capability(0)
        out["device"] = p.name
        out["capability"] = [cap[0], cap[1]]
        out["vram_mib"] = int(p.total_memory // (1024 * 1024))
        a = torch.randn(512, 512, device="cuda")
        b = torch.randn(512, 512, device="cuda")
        c = (a @ b).sum() + torch.arange(1024, device="cuda", dtype=torch.float32).sum()
        torch.cuda.synchronize()
        out["kernel_ran"] = bool(torch.isfinite(c).item())
    else:
        out["kernel_ran"] = False
except Exception as e:
    out["error"] = type(e).__name__ + ": " + str(e)[:400]
print(json.dumps(out))
`.trim();

/** Pure decision from the probe's JSON. status: ok | blocked | no-cuda | error. */
function judgeProbe(result) {
  const r = result || {};
  if (r.error && !r.torch) return { status: 'error', code: 'probe-error', message: `The CUDA probe could not run: ${r.error}` };
  if (!r.torch_cuda) {
    return { status: 'blocked', code: 'torch-cpu-only', message: `The installed PyTorch (${r.torch}) is a CPU-only build. GPU engines are blocked: they would not use the graphics card.` };
  }
  if (!r.cuda_available) {
    return { status: 'no-cuda', code: 'cuda-unavailable', message: `PyTorch ${r.torch} (CUDA ${r.torch_cuda}) cannot see a CUDA device. Check the NVIDIA driver (580 or newer) and restart. GPU engines are blocked until this passes.` };
  }
  const cap = Array.isArray(r.capability) ? r.capability : [0, 0];
  const arch = `sm_${cap[0]}${cap[1]}`;
  const archList = Array.isArray(r.arch_list) ? r.arch_list : [];
  // Machine code for the card's own architecture is required. compute_XX (PTX only) would JIT-compile at run time:
  // slow and not what was qualified, so it is not accepted.
  if (!archList.includes(arch)) {
    return {
      status: 'blocked', code: 'arch-missing', arch,
      message: `This PyTorch build (${r.torch}, CUDA ${r.torch_cuda}) has no ${arch} code for ${r.device || 'your GPU'} (it contains: ${archList.join(', ') || 'nothing'}). GPU engines are blocked; they are not run through a fallback. ${arch === 'sm_120' ? 'An RTX 50-series card needs a PyTorch build for CUDA 12.8 or newer.' : ''}`.trim(),
    };
  }
  if (!r.kernel_ran) return { status: 'blocked', code: 'kernel-failed', arch, message: `A test CUDA kernel did not produce a finite result on ${r.device || 'the GPU'}. GPU engines are blocked.` };
  return { status: 'ok', code: 'ok', arch, message: `${r.device || 'GPU'} ${arch}: PyTorch ${r.torch} (CUDA ${r.torch_cuda}) ran a test kernel.` };
}

/** Runs the probe with `python`. `runner(file, args) -> Promise<{stdout}>` is replaceable (tests use a fake). */
async function runProbe(python, { runner = defaultRunner, timeoutMs = 120000 } = {}) {
  let parsed;
  try {
    const { stdout } = await runner(python, ['-I', '-c', PROBE_SCRIPT], timeoutMs);
    const line = String(stdout).trim().split(/\r?\n/).filter(Boolean).pop() || '';
    parsed = JSON.parse(line);
  } catch (err) {
    parsed = { error: `${err.message || err}`.slice(0, 400) };
  }
  return { ...judgeProbe(parsed), raw: parsed, probedAt: new Date().toISOString() };
}

function defaultRunner(file, args, timeout) {
  return new Promise((resolve, reject) => {
    execFile(file, args, { timeout, windowsHide: true, maxBuffer: 1 << 20 }, (err, stdout, stderr) => {
      if (err && !stdout) reject(new Error(`${err.message}${stderr ? `: ${String(stderr).slice(-300)}` : ''}`));
      else resolve({ stdout });
    });
  });
}

/** Where the verdict is recorded (read by the app to keep GPU engines blocked). */
const probeFile = (L) => path.join(L.logs, 'cuda-probe.json');
async function saveProbe(L, result) {
  await fsp.mkdir(L.logs, { recursive: true });
  await fsp.writeFile(probeFile(L), JSON.stringify(result, null, 2));
}
async function loadProbe(L) {
  try { return JSON.parse(await fsp.readFile(probeFile(L), 'utf8')); } catch { return null; }
}

class GpuBlockedError extends Error {
  constructor(result) {
    super(result.message);
    this.name = 'GpuBlockedError';
    this.code = result.code;
    this.probe = result;
  }
}

if (require.main === module) {
  const python = process.argv[2];
  if (!python) { console.error('usage: node probe.js <python of the ACE-Step environment>'); process.exit(64); }
  runProbe(python).then((r) => {
    console.log(JSON.stringify(r, null, 2));
    process.exit(r.status === 'ok' ? 0 : r.status === 'error' ? 3 : 2);
  });
}

module.exports = { PROBE_SCRIPT, judgeProbe, runProbe, probeFile, saveProbe, loadProbe, GpuBlockedError };
