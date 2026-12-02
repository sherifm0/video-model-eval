"""Generation backends (Rapid-MLX serve + CLI), MP4 validation, and memory/swap gates.

All model-specific knobs (backend type, serve env, restart_per_setting,
guidance_scale, cli.bin/argv_template) come from harness/models/<id>.json.
"""

from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import harness_lib as hl  # noqa: E402
from harness import csv_utils, http_utils  # noqa: E402

OUTCOME_OK = "ok"
OUTCOME_OOM = "oom"
OUTCOME_CRASH = "crash"
OUTCOME_TIMEOUT = "timeout"
OUTCOME_BAD = "bad"
TERMINAL_OUTCOMES = {OUTCOME_OK, OUTCOME_OOM, OUTCOME_CRASH, OUTCOME_TIMEOUT, OUTCOME_BAD}


def process_rss_mib(pid: int | None) -> float | None:
    """Return RSS in MiB for `pid` via macOS `ps`, or None if unavailable."""
    if not pid:
        return None
    try:
        out = subprocess.check_output(
            ["ps", "-o", "rss=", "-p", str(pid)], text=True, timeout=5
        ).strip()
        if not out:
            return None
        return round(int(out) / 1024.0, 1)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, ValueError, FileNotFoundError):
        return None


def free_gib(path: Path = ROOT) -> float:
    st = os.statvfs(path)
    return (st.f_bavail * st.f_frsize) / (1024**3)


def read_live_memory() -> dict[str, Any]:
    """Read macOS system free% (memory_pressure) and swap used MiB (sysctl)."""
    swap_mib: float | None = None
    free_pct: float | None = None
    try:
        out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True, timeout=5)
        m = re.search(r"used\s*=\s*([0-9.]+)([MG])", out, re.I)
        if m:
            val = float(m.group(1))
            swap_mib = round(val * 1024.0 if m.group(2).upper() == "G" else val, 1)
    except Exception:  # noqa: BLE001
        pass
    try:
        out = subprocess.check_output(["memory_pressure"], text=True, timeout=10)
        m = re.search(r"System-wide memory free percentage:\s*([0-9.]+)%", out)
        if m:
            free_pct = float(m.group(1))
    except Exception:  # noqa: BLE001
        pass
    return {"swap_used_mib": swap_mib, "memory_free_pct": free_pct}


def wait_for_memory_headroom(
    *,
    min_free_pct: float | None,
    max_swap_mib: float | None,
    label: str,
    max_wait_s: float = 300.0,
    poll_s: float = 15.0,
) -> bool:
    """Pause until macOS memory_pressure free% and swap look safe, or fail after max_wait_s."""
    need_free = min_free_pct is not None and min_free_pct > 0
    need_swap = max_swap_mib is not None and max_swap_mib > 0
    if not need_free and not need_swap:
        return True
    deadline = time.time() + max_wait_s
    while True:
        live = read_live_memory()
        free_pct = live["memory_free_pct"]
        swap_mib = live["swap_used_mib"]
        ok_free = (not need_free) or free_pct is None or free_pct >= float(min_free_pct)
        ok_swap = (not need_swap) or swap_mib is None or swap_mib <= float(max_swap_mib)
        if ok_free and ok_swap:
            if free_pct is not None or swap_mib is not None:
                print(
                    f"{label} mem_ok free%={free_pct} swap_mib={swap_mib}",
                    flush=True,
                )
            return True
        remaining = deadline - time.time()
        if remaining <= 0:
            print(
                f"MEM_GATE: still stressed after {max_wait_s:.0f}s "
                f"(free%={free_pct} need>={min_free_pct}; "
                f"swap_mib={swap_mib} max={max_swap_mib}); stopping before {label}.",
                flush=True,
            )
            return False
        sleep_for = min(poll_s, remaining)
        print(
            f"{label} MEM_BACKOFF free%={free_pct} swap_mib={swap_mib} "
            f"sleep {sleep_for:.0f}s (need free%>={min_free_pct}, "
            f"swap<={max_swap_mib})",
            flush=True,
        )
        time.sleep(sleep_for)


class SwapWatchdog:
    """Sample process RSS + macOS swap/memory_pressure; SIGKILL pid on swap breach."""

    def __init__(
        self,
        pid: int | None,
        *,
        swap_limit_mib: float | None = None,
        interval_s: float = 2.0,
        kill_process_group: bool = False,
    ) -> None:
        self.pid = pid
        self.swap_limit_mib = swap_limit_mib
        self.interval_s = interval_s
        self.kill_process_group = kill_process_group
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.peak_rss_mib: float | None = None
        self.peak_swap_mib: float | None = None
        self.min_free_pct: float | None = None
        self.killed_for_swap = False
        self.kill_detail = ""

    def _sample(self) -> None:
        rss = process_rss_mib(self.pid)
        if rss is not None:
            self.peak_rss_mib = rss if self.peak_rss_mib is None else max(self.peak_rss_mib, rss)
        mem = read_live_memory()
        swap = mem["swap_used_mib"]
        if swap is not None:
            self.peak_swap_mib = swap if self.peak_swap_mib is None else max(self.peak_swap_mib, swap)
            if (
                self.swap_limit_mib is not None
                and self.swap_limit_mib > 0
                and swap >= self.swap_limit_mib
                and not self.killed_for_swap
            ):
                self.killed_for_swap = True
                self.kill_detail = (
                    f"swap used {swap:.0f} MiB >= limit {self.swap_limit_mib:.0f} MiB; "
                    f"killing pid={self.pid}"
                )
                print(f"SAFETY: {self.kill_detail}", flush=True)
                if self.pid:
                    try:
                        if self.kill_process_group:
                            os.killpg(self.pid, signal.SIGKILL)
                        else:
                            os.kill(self.pid, signal.SIGKILL)
                    except OSError:
                        pass
        free = mem["memory_free_pct"]
        if free is not None:
            self.min_free_pct = free if self.min_free_pct is None else min(self.min_free_pct, free)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self._sample()
            except Exception:  # noqa: BLE001
                pass
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        self._sample()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self._sample()
        return {
            "peak_memory_rss_mib": round(self.peak_rss_mib, 1) if self.peak_rss_mib is not None else "",
            "peak_swap_used_mib": round(self.peak_swap_mib, 1) if self.peak_swap_mib is not None else "",
            "min_memory_free_pct": round(self.min_free_pct, 1) if self.min_free_pct is not None else "",
            "killed_for_swap": self.killed_for_swap,
            "kill_detail": self.kill_detail,
        }


def validate_mp4(
    dest: Path,
    *,
    expect_frames: int,
    expect_w: int,
    expect_h: int,
    expect_seconds: int,
) -> str | None:
    """Return None when `dest` matches expected dimensions, frame count, and duration."""
    if not dest.exists() or dest.stat().st_size < 1024:
        return "missing or tiny file"
    try:
        probe = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_frames",
                "-show_entries",
                "stream=width,height,nb_read_frames",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1",
                str(dest),
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
    except Exception as exc:  # noqa: BLE001
        return f"ffprobe failed: {exc}"
    if probe.returncode != 0:
        return f"ffprobe error: {(probe.stderr or '')[:200]}"
    info = dict(line.split("=", 1) for line in probe.stdout.splitlines() if "=" in line)
    try:
        dur = float(info.get("duration") or 0)
        frames = int(info.get("nb_read_frames") or 0)
        w = int(info.get("width") or 0)
        h = int(info.get("height") or 0)
    except ValueError:
        return f"unparseable ffprobe: {info}"
    if w != expect_w or h != expect_h:
        return f"unexpected size {w}x{h} (want {expect_w}x{expect_h})"
    if frames != expect_frames:
        return f"expected {expect_frames} frames, got {frames}"
    if expect_seconds <= 2:
        dur_ok = 1.5 <= dur <= 2.8
    elif expect_seconds <= 5:
        dur_ok = (expect_seconds - 0.8) <= dur <= (expect_seconds + 0.8)
    else:
        dur_ok = abs(dur - expect_seconds) <= 0.8
    if not dur_ok:
        return f"unexpected duration {dur} (want ~{expect_seconds}s)"
    return None


def classify_outcome(err: str, killed_swap: bool) -> str:
    low = (err or "").lower()
    if killed_swap or "out of memory" in low or "oom" in low:
        return OUTCOME_OOM
    if "timeout" in low:
        return OUTCOME_TIMEOUT
    if "ffprobe" in low or "unexpected" in low or "tiny file" in low or "frames" in low:
        return OUTCOME_BAD
    if "crash" in low or "exited" in low or "connection" in low:
        return OUTCOME_CRASH
    if "refus" in low or "policy" in low or "safety" in low or "content" in low:
        return OUTCOME_BAD
    return OUTCOME_CRASH if err else OUTCOME_BAD


class ServeManager:
    """Adapter-driven local `rapid-mlx serve` lifecycle on port 8001."""

    def __init__(
        self,
        *,
        adapter: dict[str, Any],
        base_url: str,
        serve_port: int,
        serve_log: Path,
        manage_server: bool = True,
        venv_bin: Path | None = None,
    ) -> None:
        self.adapter = adapter
        self.model = str(adapter["alias"])
        self.base_url = base_url.rstrip("/")
        self.port = int(serve_port)
        self.log_path = serve_log
        self.manage_server = manage_server
        self.venv_bin = venv_bin or (ROOT / ".venv" / "bin")
        self.proc: subprocess.Popen[str] | None = None
        self.current_steps: int | None = None

    def health_ok(self) -> bool:
        return http_utils.health_ok(self.base_url, timeout=5.0)

    def find_listener_pid(self) -> int | None:
        try:
            out = subprocess.check_output(
                ["lsof", "-nP", f"-iTCP:{self.port}", "-sTCP:LISTEN", "-t"],
                text=True,
            ).strip()
        except (subprocess.CalledProcessError, FileNotFoundError):
            return None
        if not out:
            return None
        return int(out.splitlines()[0])

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
            self.proc = None
            self.current_steps = None
            return
        pid = self.find_listener_pid()
        if pid is None:
            self.current_steps = None
            return
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            self.current_steps = None
            return
        deadline = time.time() + 45
        while time.time() < deadline:
            if self.find_listener_pid() is None:
                break
            time.sleep(1)
        else:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        self.current_steps = None

    def start(self, steps: int) -> None:
        csv_utils.ensure_parent(self.log_path)
        rapid = self.venv_bin / "rapid-mlx"
        env = os.environ.copy()
        env["PATH"] = f"{self.venv_bin}:{env.get('PATH', '')}"
        env["RAPID_MLX_TELEMETRY"] = "0"
        env["DO_NOT_TRACK"] = "1"
        env["RAPID_MLX_NO_BANNER"] = "1"
        env.update(hl.serve_env_for_setting(self.adapter, steps))
        log_f = self.log_path.open("a")
        log_f.write(
            f"\n===== start steps={steps} model={self.model} at {csv_utils.utc_now()} =====\n"
        )
        log_f.flush()
        # Keep serve in its own session so terminal SIGHUP never kills it mid-boot.
        self.proc = subprocess.Popen(
            [
                str(rapid),
                "--no-banner",
                "serve",
                self.model,
                "--port",
                str(self.port),
                "--no-preflight",
            ],
            cwd=str(ROOT),
            env=env,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        boot_timeout = float((self.adapter.get("serve") or {}).get("boot_timeout_s") or 600)

        def _check_alive() -> None:
            if self.proc is not None and self.proc.poll() is not None:
                raise RuntimeError(
                    f"rapid-mlx serve exited early with code {self.proc.returncode}; "
                    f"see {self.log_path}"
                )

        if http_utils.wait_for_health(
            self.base_url,
            timeout_s=boot_timeout,
            poll_interval_s=2.0,
            on_poll=_check_alive,
        ):
            self.current_steps = steps
            key = (self.adapter.get("serve") or {}).get("setting_env_key")
            note = f" {key}={steps}" if key else " (fixed/distilled settings)"
            print(f"serve ready on {self.base_url} model={self.model}{note}", flush=True)
            return
        raise TimeoutError(
            f"server did not become ready within {boot_timeout}s; see {self.log_path}"
        )

    def ensure_steps(self, steps: int) -> None:
        restart = bool((self.adapter.get("serve") or {}).get("restart_per_setting", True))
        if not self.manage_server:
            if not self.health_ok():
                raise RuntimeError(
                    f"server not ready at {self.base_url}; start rapid-mlx serve "
                    f"for model={self.model} steps/setting={steps} or enable manage_server"
                )
            if self.current_steps != steps:
                print(
                    f"WARNING: manage_server=false; cannot verify steps={steps}. "
                    f"Ensure running serve matches model={self.model}.",
                    flush=True,
                )
                self.current_steps = steps
            return
        if self.health_ok() and self.current_steps == steps:
            return
        if self.health_ok() and not restart and self.current_steps is not None:
            self.current_steps = steps
            return
        print(
            f"restarting serve for steps={steps} model={self.model} on port {self.port}...",
            flush=True,
        )
        self.stop()
        time.sleep(2)
        self.start(steps)


class ServeClient:
    """Thin client over Rapid-MLX `/v1/videos` endpoints."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        guidance_scale: float | None,
        poll_interval_s: float = 2.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.guidance_scale = guidance_scale
        self.poll_interval_s = poll_interval_s

    def create_job(
        self,
        *,
        prompt_text: str,
        seconds: int,
        resolution: str,
        seed: int,
    ) -> dict[str, Any]:
        fields = {
            "model": self.model,
            "prompt": prompt_text,
            "seconds": str(seconds),
            "size": resolution,
            "seed": str(seed),
        }
        if self.guidance_scale is not None:
            fields["guidance_scale"] = str(self.guidance_scale)
        code, payload = http_utils.post_multipart_json(
            f"{self.base_url}/v1/videos",
            fields,
            timeout=60.0,
        )
        if code >= 400 or not isinstance(payload, dict) or "id" not in payload:
            raise RuntimeError(f"create failed HTTP {code}: {payload}")
        return payload

    def poll_job(self, job_id: str, timeout_s: float) -> dict[str, Any]:
        return http_utils.poll_json_until(
            f"{self.base_url}/v1/videos/{job_id}",
            terminal_statuses=("completed", "failed", "cancelled", "canceled"),
            timeout_s=timeout_s,
            poll_interval_s=self.poll_interval_s,
            request_timeout=30.0,
        )

    def download_content(self, job_id: str, dest: Path) -> None:
        url = f"{self.base_url}/v1/videos/{job_id}/content"
        http_utils.download_file(url, dest, timeout=120.0)
        if not dest.exists() or dest.stat().st_size == 0:
            raise RuntimeError("empty content download")


def run_serve_clip(
    *,
    serve: ServeManager,
    client: ServeClient,
    prompt_text: str,
    seconds: int,
    resolution: str,
    seed: int,
    dest: Path,
    timeout_s: float,
    expect_frames: int,
    expect_w: int,
    expect_h: int,
    swap_limit_mib: float | None,
) -> tuple[str, str, str, float, dict[str, Any], str]:
    """Generate one clip via Rapid-MLX serve and validate the resulting MP4."""
    serve_pid = serve.find_listener_pid()
    watchdog = SwapWatchdog(serve_pid, swap_limit_mib=swap_limit_mib)
    watchdog.start()
    t0 = time.perf_counter()
    job_id = ""
    exc: BaseException | None = None
    err_text = ""
    try:
        job = client.create_job(
            prompt_text=prompt_text,
            seconds=seconds,
            resolution=resolution,
            seed=seed,
        )
        job_id = str(job["id"])
        status_payload = client.poll_job(job_id, timeout_s)
        status = status_payload.get("status")
        if status != "completed":
            err_text = str(status_payload.get("error") or f"status={status}")
            raise RuntimeError(err_text)
        client.download_content(job_id, dest)
        bad = validate_mp4(
            dest,
            expect_frames=expect_frames,
            expect_w=expect_w,
            expect_h=expect_h,
            expect_seconds=seconds,
        )
        if bad:
            err_text = bad
            raise RuntimeError(bad)
    except BaseException as e:  # noqa: BLE001
        exc = e
        err_text = f"{type(e).__name__}: {e}"
    latency = round(time.perf_counter() - t0, 1)
    mem = watchdog.stop()
    killed_swap = bool(mem.get("killed_for_swap"))
    if killed_swap and not err_text:
        err_text = str(mem.get("kill_detail") or "killed for swap")
    if exc is None and not killed_swap:
        return OUTCOME_OK, "ok", "", latency, mem, job_id
    return classify_outcome(err_text, killed_swap), "error", err_text, latency, mem, job_id


def run_cli_clip(
    *,
    adapter: dict[str, Any],
    prompt_text: str,
    seed: int,
    dest: Path,
    timeout_s: float,
    expect_frames: int,
    expect_w: int,
    expect_h: int,
    expect_seconds: int,
    fps: int,
    swap_limit_mib: float | None,
) -> tuple[str, str, str, float, dict[str, Any], str]:
    """Generate one clip via an adapter's CLI backend and validate the MP4."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    argv = hl.build_cli_argv(
        adapter,
        prompt=prompt_text,
        output=dest,
        width=expect_w,
        height=expect_h,
        frames=expect_frames,
        seed=seed,
        fps=fps,
    )
    t0 = time.perf_counter()
    err_text = ""
    watchdog: SwapWatchdog | None = None
    try:
        proc = subprocess.Popen(
            argv,
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        watchdog = SwapWatchdog(
            proc.pid,
            swap_limit_mib=swap_limit_mib,
            kill_process_group=True,
        )
        watchdog.start()
        deadline = time.monotonic() + timeout_s
        chunks: list[str] = []
        while proc.poll() is None:
            if time.monotonic() > deadline:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    proc.kill()
                err_text = f"timeout after {timeout_s:.0f}s"
                break
            time.sleep(1.0)
        rest, _ = proc.communicate(timeout=30) if proc.poll() is not None else ("", None)
        if rest:
            chunks.append(rest)
        if not err_text and proc.returncode != 0:
            tail = "".join(chunks)[-800:]
            err_text = f"cli exit {proc.returncode}: {tail}"
        if not err_text:
            bad = validate_mp4(
                dest,
                expect_frames=expect_frames,
                expect_w=expect_w,
                expect_h=expect_h,
                expect_seconds=expect_seconds,
            )
            if bad:
                err_text = bad
    except BaseException as e:  # noqa: BLE001
        err_text = f"{type(e).__name__}: {e}"
    latency = round(time.perf_counter() - t0, 1)
    mem = watchdog.stop() if watchdog is not None else {}
    killed_swap = bool(mem.get("killed_for_swap"))
    if killed_swap and not err_text:
        err_text = str(mem.get("kill_detail") or "killed for swap")
    if not err_text and not killed_swap:
        return OUTCOME_OK, "ok", "", latency, mem, "cli"
    return classify_outcome(err_text, killed_swap), "error", err_text, latency, mem, "cli"
