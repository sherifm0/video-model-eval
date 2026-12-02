#!/usr/bin/env bash
# Forced LTX-2.5 q8 pull with free-space floor guard. Download only.
set -u
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
LOG_DIR="$ROOT/results/ltx_pull"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/pull.log"
GUARD="$LOG_DIR/guard.log"
FLOOR=$((3 * 1024 * 1024 * 1024))  # 3 GiB
export PYTHONUNBUFFERED=1
trap '' HUP

{
  echo ""
  echo "===== LTX pull relaunch $(date '+%Y-%m-%d %H:%M:%S %Z') ====="
  echo "alias=ltx-2.5-mlx-q8 --force-disk-check floor_bytes=$FLOOR"
  df -h /System/Volumes/Data | tail -1
} >> "$LOG"

# Prefer caffeinate wrapper
if command -v caffeinate >/dev/null 2>&1; then
  caffeinate -i "$ROOT/.venv/bin/rapid-mlx" pull ltx-2.5-mlx-q8 --force-disk-check >>"$LOG" 2>&1 &
else
  "$ROOT/.venv/bin/rapid-mlx" pull ltx-2.5-mlx-q8 --force-disk-check >>"$LOG" 2>&1 &
fi
PULL_PID=$!
echo "$PULL_PID" > "$LOG_DIR/pull.pid"
echo "pull_pid=$PULL_PID" >> "$LOG"

# Monitor free space; stop pull before disk fills
while kill -0 "$PULL_PID" 2>/dev/null; do
  FREE=$(python3 -c 'import shutil; print(shutil.disk_usage("/System/Volumes/Data").free)')
  echo "$(date '+%Y-%m-%d %H:%M:%S %Z') free_bytes=$FREE" >> "$GUARD"
  if [ "$FREE" -lt "$FLOOR" ]; then
    {
      echo "GUARD_TRIP free_bytes=$FREE < $FLOOR — SIGTERM pull tree $(date '+%Y-%m-%d %H:%M:%S %Z')"
    } | tee -a "$GUARD" >> "$LOG"
    # Kill process group / children first
    pkill -TERM -P "$PULL_PID" 2>/dev/null || true
    kill -TERM "$PULL_PID" 2>/dev/null || true
    sleep 8
    if kill -0 "$PULL_PID" 2>/dev/null; then
      echo "GUARD escalate SIGKILL" | tee -a "$GUARD" >> "$LOG"
      pkill -KILL -P "$PULL_PID" 2>/dev/null || true
      kill -KILL "$PULL_PID" 2>/dev/null || true
    fi
    echo "GUARD_STOPPED $(date '+%Y-%m-%d %H:%M:%S %Z')" | tee -a "$GUARD" >> "$LOG"
    break
  fi
  sleep 15
done

wait "$PULL_PID" 2>/dev/null
EC=$?
echo "PULL_EXIT:$EC $(date '+%Y-%m-%d %H:%M:%S %Z')" | tee -a "$GUARD" >> "$LOG"

# Final sizes
python3 - <<'PY' >> "$LOG"
from pathlib import Path
import json, time, shutil
hub = Path.home() / ".cache/huggingface/hub"
ltx = hub / "models--MrMofer--ltx-2.5-mlx-q8"

def du(p: Path) -> int:
    if not p.exists():
        return 0
    total = 0
    for f in p.rglob("*"):
        if f.is_file() and not f.is_symlink():
            try:
                total += f.stat().st_size
            except OSError:
                pass
    return total

start = json.loads(Path("results/ltx_pull/start_meta.json").read_text())
ltx_b = du(ltx)
hub_b = du(hub)
free = shutil.disk_usage("/System/Volumes/Data").free
inc = sum(1 for f in ltx.rglob("*") if f.is_file() and "incomplete" in f.name)
meta = {
    "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "free_bytes": free,
    "ltx_dir_bytes": ltx_b,
    "hub_total_bytes": hub_b,
    "delta_hub_bytes": hub_b - start["hub_total_bytes"],
    "incomplete_files": inc,
}
Path("results/ltx_pull/end_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
print("END_META", json.dumps(meta))
PY

echo "DONE_WRAPPER $(date '+%Y-%m-%d %H:%M:%S %Z')" >> "$LOG"
