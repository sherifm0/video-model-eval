#!/bin/sh
# Start the read-only viewer fully detached (own session). Log: viewer/viewer.log, pid: viewer/viewer.pid
cd "$(dirname "$0")" || exit 1
if [ -f viewer.pid ] && kill -0 "$(cat viewer.pid)" 2>/dev/null; then
  echo "already running (pid $(cat viewer.pid))"; exit 0
fi
PY=../.venv/bin/python; [ -x "$PY" ] || PY=python3
"$PY" - "${1:-8765}" <<'PYEOF'
import subprocess, sys
log = open("viewer.log", "ab")
p = subprocess.Popen([sys.executable, "serve.py", "--port", sys.argv[1]], stdout=log, stderr=log,
                     stdin=subprocess.DEVNULL, start_new_session=True)
open("viewer.pid", "w").write(str(p.pid))
print(f"started pid {p.pid} on http://127.0.0.1:{sys.argv[1]}/")
PYEOF
