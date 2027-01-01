#!/usr/bin/env python3
"""Live progress watcher + Colab Jupyter kernel keepalive for eval-worker."""
import subprocess
import sys
import time
from datetime import datetime

SESSION = sys.argv[1] if len(sys.argv) > 1 else "eval-worker"
INTERVAL = int(sys.argv[2]) if len(sys.argv) > 2 else 60

KEEPALIVE_CODE = r"""
import os, pathlib, subprocess
p = pathlib.Path('/tmp/all5.log')
print('--- /tmp/all5.log (tail 12) ---')
if p.exists():
    lines = p.read_text(errors='replace').splitlines()
    print('\n'.join(lines[-12:]))
else:
    print('(no log yet)')
dones = sorted(str(x.name) for x in pathlib.Path('/content/drive/MyDrive/opengp_eval/runs').glob('DONE_*'))
all_done = pathlib.Path('/content/drive/MyDrive/opengp_eval/runs/ALL_5_DONE').exists()
print('--- Drive DONE markers:', dones, 'ALL_5_DONE:', all_done)
gpu = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
print('--- GPU:', gpu)
"""

while True:
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"\n[{ts}] ===== polling {SESSION} (keeps Jupyter kernel alive) =====", flush=True)
    proc = subprocess.run(
        ["colab", "--auth=oauth2", "exec", "-s", SESSION],
        input=KEEPALIVE_CODE,
        text=True,
        capture_output=True,
    )
    print(proc.stdout.strip(), flush=True)
    if proc.stderr.strip():
        print("[stderr]", proc.stderr.strip(), file=sys.stderr, flush=True)
    if "ALL_5_DONE: True" in proc.stdout:
        print("\n[DONE] ALL_5_DONE detected! Stopping watcher.", flush=True)
        break
    if proc.returncode != 0 and "not found" in (proc.stdout + proc.stderr).lower():
        print("\n[ERROR] Session appears gone. Stopping watcher.", flush=True)
        break
    time.sleep(INTERVAL)
