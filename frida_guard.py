#!/usr/bin/env python3
"""Run Frida with signal protection installed before app processes resume.

Spawn mode launches through Android while Frida spawn gating is active. Attach
mode first protects an existing process group and uses the same gated launch
path only if attaching that group fails.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import re
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable


FRIDA_SPAWN_GATING_WATCHDOG_SECONDS = 8.0
FRIDA_WATCHDOG_SAFETY_MARGIN_SECONDS = 1.5
TARGET_SPAWN_PROTECTION_DEADLINE_SECONDS = (
    FRIDA_SPAWN_GATING_WATCHDOG_SECONDS - FRIDA_WATCHDOG_SAFETY_MARGIN_SECONDS
)
PRIMARY_SPAWN_PROTECTION_DEADLINE_SECONDS = 7.0
PRIMARY_TERMINATION_RETRY_WINDOW_SECONDS = 20.0
FRIDA_KILL_WORKER_LIMIT = 4

_frida_kill_slots = threading.BoundedSemaphore(FRIDA_KILL_WORKER_LIMIT)
_frida_kill_lock = threading.Lock()
_frida_kill_inflight: set[tuple[int, int]] = set()


def emit(event: str, **fields: Any) -> None:
    print(
        json.dumps({"event": event, **fields}, ensure_ascii=False, default=str),
        flush=True,
    )


def is_target(package: str, identifiers: tuple[str | None, ...]) -> bool:
    return any(
        value == package or (value or "").startswith(package + ":")
        for value in identifiers
    )


def is_primary_package_process(package: str, identifier: str | None) -> bool:
    """Match the package's main process without claiming named app services."""
    return identifier == package


def is_pending_primary_spawn(
    package: str, identifier: str | None, launch_inflight: threading.Event
) -> bool:
    """Recognize a main-process spawn while an Android launch may still arrive."""
    return launch_inflight.is_set() and is_primary_package_process(package, identifier)


def preserve_uncertain_primary_launch(
    launch_inflight: threading.Event,
    launch_uncertain: threading.Event,
    primary_pid: int | None,
    deadline: SpawnGateDeadline | None,
    resolution_complete: threading.Event | None = None,
) -> bool:
    """Keep spawn gating armed when Android may still deliver the main process."""
    if resolution_complete is not None and resolution_complete.is_set():
        return False
    launch_uncertain.set()
    if primary_pid is None:
        launch_inflight.set()
    if deadline is not None:
        deadline.cancel()
    return True


def preserve_interrupted_primary_launch(
    state_lock: Any,
    launch_inflight: threading.Event,
    launch_uncertain: threading.Event,
    primary_pid: Callable[[], int | None],
    resolution_complete: threading.Event,
    deadline: SpawnGateDeadline | None,
) -> bool:
    """Retain gating unless primary protection or termination is complete.

    The readiness event is only a wakeup signal: the deadline timer also sets
    it before cleanup has finished. The lock serializes this decision with the
    spawn worker's PID and completion updates.
    """
    with state_lock:
        current_pid = primary_pid()
        if (
            (not launch_inflight.is_set() and current_pid is None)
            or resolution_complete.is_set()
        ):
            return False
        return preserve_uncertain_primary_launch(
            launch_inflight,
            launch_uncertain,
            current_pid,
            deadline,
            resolution_complete,
        )


def primary_spawn_state_snapshot(
    state_lock: Any,
    primary_pid: Callable[[], int | None],
    launch_inflight: threading.Event,
) -> tuple[int | None, bool]:
    """Read the PID and launch state as one atomic worker transition."""
    with state_lock:
        return primary_pid(), launch_inflight.is_set()


def preserve_timed_out_primary_launch(
    state_lock: Any,
    primary_ready: threading.Event,
    primary_pid: Callable[[], int | None],
    launch_inflight: threading.Event,
    launch_uncertain: threading.Event,
    resolution_complete: threading.Event,
    deadline: SpawnGateDeadline | None,
) -> tuple[bool, int | None, bool, bool, bool]:
    """Snapshot timeout state and preserve gating as one locked transition."""
    with state_lock:
        ready = primary_ready.is_set()
        current_pid = primary_pid()
        uncertainty_preserved = False
        if not ready:
            uncertainty_preserved = preserve_uncertain_primary_launch(
                launch_inflight,
                launch_uncertain,
                current_pid,
                deadline,
                resolution_complete,
            )
        return (
            ready,
            current_pid,
            uncertainty_preserved,
            resolution_complete.is_set(),
            launch_inflight.is_set(),
        )


def primary_spawn_error_snapshot(
    state_lock: Any,
    primary_pid: Callable[[], int | None],
    primary_error: Callable[[], str | None],
    launch_inflight: threading.Event,
    launch_uncertain: threading.Event,
    resolution_complete: threading.Event,
    deadline: SpawnGateDeadline | None,
) -> tuple[int | None, str | None, bool, bool]:
    """Read a primary spawn error and preserve any unresolved launch atomically."""
    with state_lock:
        current_pid = primary_pid()
        current_error = primary_error()
        uncertainty_preserved = False
        if current_error is not None and current_pid is None:
            uncertainty_preserved = preserve_uncertain_primary_launch(
                launch_inflight,
                launch_uncertain,
                current_pid,
                deadline,
                resolution_complete,
            )
        return (
            current_pid,
            current_error,
            uncertainty_preserved,
            not uncertainty_preserved and resolution_complete.is_set(),
        )


def uncertain_launch_recovery_owner(primary_pid: int | None) -> str:
    """Choose who owns recovery while the launch result remains uncertain."""
    return "spawn-worker" if primary_pid is not None else "device-spawn-gating"


def primary_deadline_cleanup_action(
    primary_pid: int | None, launch_inflight: bool
) -> str:
    """Avoid package-wide cleanup while an Android launch can still arrive."""
    if primary_pid is not None:
        return "terminate-known-pid"
    if launch_inflight:
        return "wait-for-spawn-event"
    return "force-stop-package"


def should_defer_uncertain_launch_shutdown(
    launch_uncertain: threading.Event, spawn_gating_lost: threading.Event
) -> bool:
    """Wait for an uncertain launch only while Frida still holds the gate."""
    return launch_uncertain.is_set() and not spawn_gating_lost.is_set()


def has_spawn_gating_watchdog(version: Any) -> bool:
    match = re.match(r"^(\d+)\.(\d+)", str(version or ""))
    if match is None:
        return True
    return (int(match.group(1)), int(match.group(2))) >= (17, 16)


def requires_spawn_gate_deadline(source: str, watchdog_available: bool) -> bool:
    """Only unsolicited device spawns use Frida's short gate watchdog."""
    return watchdog_available and source == "device-spawn-gating"


def target_spawn_expiry_batch(expired_pid: int, pending_pids: set[int]) -> list[int]:
    """Return only the still-pending PID whose own gated-spawn deadline expired."""
    return [expired_pid] if expired_pid in pending_pids else []


def bounded_wait_seconds(timeout: float, deadline: float | None) -> float:
    """Cap a readiness wait at a shared startup deadline when one exists."""
    if deadline is None:
        return timeout
    return max(0.0, min(timeout, deadline - time.monotonic()))


def retry_until(
    attempt: Callable[[], bool],
    retry_delay: float,
    *,
    deadline: float | None = None,
    stop_event: threading.Event | None = None,
) -> bool:
    """Retry on the current worker until success, shutdown, or a deadline."""
    while True:
        if stop_event is not None and stop_event.is_set():
            return False
        if deadline is not None and time.monotonic() >= deadline:
            return False
        if attempt():
            return True
        remaining = None if deadline is None else deadline - time.monotonic()
        if remaining is not None and remaining <= 0:
            return False
        wait_for = retry_delay if remaining is None else min(retry_delay, remaining)
        if stop_event is None:
            time.sleep(wait_for)
        elif stop_event.wait(wait_for):
            return False


class SpawnGateDeadline:
    """Bound target protection work before Frida's Android gate watchdog."""

    def __init__(self, timeout: float, on_expire: Any) -> None:
        self._deadline = time.monotonic() + timeout
        self._on_expire = on_expire
        self._lock = threading.Lock()
        self._state = "pending"
        self._timer = threading.Timer(timeout, self._expire)
        self._timer.daemon = True
        try:
            self._timer.start()
            self._armed = True
        except Exception as error:
            self._armed = False
            with self._lock:
                self._state = "expired"
            self._timer_start_error = str(error)

    @property
    def armed(self) -> bool:
        """Whether a timer thread was created to enforce the deadline."""
        return self._armed

    def _expire(self) -> None:
        with self._lock:
            if self._state != "pending":
                return
            self._state = "expired"
        self._on_expire()

    def finish(self) -> bool:
        """Mark protection complete; return false if the deadline already won."""
        with self._lock:
            if self._state == "expired":
                return False
            if time.monotonic() >= self._deadline:
                self._state = "expired"
                expired = True
            else:
                self._state = "finished"
                expired = False
            self._timer.cancel()
        if expired:
            self._on_expire()
            return False
        return True

    def cancel(self) -> None:
        with self._lock:
            if self._state == "pending":
                self._state = "finished"
            self._timer.cancel()


def enable_device_spawn_gating(device: Any) -> None:
    try:
        device.enable_spawn_gating()
    except Exception as error:
        raise RuntimeError(f"could not enable Frida device spawn gating: {error}") from error
    emit("device_spawn_gating_enabled", scope="default")


def adb_signal(
    adb: str,
    device_id: str,
    pid: int,
    signal_name: str,
    timeout: float | None = None,
) -> None:
    result = subprocess.run(
        [
            adb,
            "-s",
            device_id,
            "shell",
            f"su -c 'kill -{signal_name} {pid}'",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"adb kill -{signal_name} {pid} failed: "
            f"{result.stderr.strip() or result.stdout.strip()}"
        )


def adb_force_stop(
    adb: str, device_id: str, package: str, timeout: float | None = None
) -> None:
    result = subprocess.run(
        [
            adb,
            "-s",
            device_id,
            "shell",
            f"su -c 'am force-stop {package}'",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"adb force-stop {package} failed: "
            f"{result.stderr.strip() or result.stdout.strip()}"
        )


def adb_launch_package(
    adb: str, device_id: str, package: str, timeout: float
) -> None:
    """Ask Android to launch the package while Frida holds its gated process."""
    result = subprocess.run(
        [adb, "-s", device_id, "shell", "monkey", "-p", package, "1"],
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Android could not launch {package}: "
            f"{result.stderr.strip() or result.stdout.strip()}"
        )


def adb_kill_target_process(
    adb: str, device_id: str, pid: int, package: str, timeout: float
) -> None:
    adb_kill_target_processes(adb, device_id, [pid], package, timeout)


def adb_kill_target_processes(
    adb: str,
    device_id: str,
    pids: list[int],
    package: str,
    timeout: float,
) -> None:
    safe_pids = sorted({int(pid) for pid in pids if int(pid) > 0})
    if not safe_pids:
        raise RuntimeError("no target PIDs were available for the guarded kill")
    package_value = shlex.quote(package)
    remote_command = (
        f"package={package_value}; failed=0; "
        f"for pid in {' '.join(str(pid) for pid in safe_pids)}; do "
        "if [ ! -d /proc/$pid ]; then continue; fi; "
        "if [ ! -r /proc/$pid/cmdline ]; then failed=1; continue; fi; "
        "cmdline=$(tr '\\000' ' ' < /proc/$pid/cmdline 2>/dev/null) || "
        "{ failed=1; continue; }; "
        "case \"$cmdline\" in \"$package\"|\"$package\":*|\"$package \"*) "
        "if ! kill -KILL \"$pid\" 2>/dev/null && [ -d /proc/$pid ]; "
        "then failed=1; fi ;; "
        "*) failed=1 ;; "
        "esac; done; [ \"$failed\" -eq 0 ]"
    )
    result = subprocess.run(
        [adb, "-s", device_id, "shell", f"su -c {shlex.quote(remote_command)}"],
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"could not safely kill target PIDs {safe_pids}: "
            f"{result.stderr.strip() or result.stdout.strip()}"
        )


def frida_device_kill(
    device: Any, pid: int, timeout: float
) -> tuple[bool, str | None]:
    """Bound a Frida RPC kill so a stuck transport cannot consume the watchdog margin."""
    if timeout <= 0:
        return False, "Frida kill deadline elapsed before the request started"
    worker_key = (id(device), pid)
    with _frida_kill_lock:
        if worker_key in _frida_kill_inflight:
            return False, f"Frida kill {pid} is already in progress"
        if not _frida_kill_slots.acquire(blocking=False):
            return False, "Frida kill worker limit reached"
        _frida_kill_inflight.add(worker_key)

    completed = threading.Event()
    outcome: dict[str, Any] = {}
    release_lock = threading.Lock()
    slot_released = False

    def release_slot() -> None:
        nonlocal slot_released
        with release_lock:
            if slot_released:
                return
            slot_released = True
        with _frida_kill_lock:
            _frida_kill_inflight.discard(worker_key)
        _frida_kill_slots.release()

    def kill() -> None:
        try:
            device.kill(pid)
            outcome["succeeded"] = True
        except Exception as error:
            outcome["error"] = str(error)
        finally:
            release_slot()
            completed.set()

    worker: threading.Thread | None = None
    try:
        worker = threading.Thread(
            target=kill, name=f"frida-kill-{pid}", daemon=True
        )
        worker.start()
    except Exception as error:
        if worker is None or not worker.is_alive():
            release_slot()
        return False, f"could not start Frida kill worker for {pid}: {error}"
    if not completed.wait(timeout):
        return False, f"Frida kill {pid} timed out after {timeout:.2f}s"
    if outcome.get("succeeded"):
        return True, None
    return False, str(outcome.get("error", f"Frida kill {pid} failed"))


def resume_gated_spawn(device: Any, pid: int) -> tuple[bool, str | None]:
    """Acknowledge a gated spawn and cancel Frida's per-PID watchdog."""
    try:
        device.resume(pid)
    except Exception as error:
        return False, str(error)
    return True, None


def terminate_pending_target_spawns(
    device: Any,
    adb: str,
    device_id: str,
    package: str,
    pids: list[int],
    timeout: float,
    deadline: float | None = None,
) -> tuple[bool, str | None, list[str]]:
    """Try Frida kill, verified PID kill, then package force-stop."""
    safe_pids = sorted({int(pid) for pid in pids if int(pid) > 0})
    if not safe_pids:
        return False, None, ["no pending target PIDs were available"]

    failures: list[str] = []
    frida_killed: list[int] = []
    remaining_pids = len(safe_pids)
    for pid in safe_pids:
        if deadline is None:
            remaining = timeout
        else:
            fallback_reserve = 2 * timeout
            frida_budget = max(
                0.0, deadline - time.monotonic() - fallback_reserve
            )
            remaining = min(timeout, frida_budget / remaining_pids)
        if remaining <= 0:
            failures.append("watchdog safety deadline elapsed before all Frida kills")
            break
        killed, error = frida_device_kill(device, pid, remaining)
        remaining_pids -= 1
        if killed:
            resumed, resume_error = resume_gated_spawn(device, pid)
            if resumed:
                frida_killed.append(pid)
            else:
                failures.append(f"Frida resume {pid}: {resume_error}")
        else:
            failures.append(f"Frida kill {pid}: {error}")
    if len(frida_killed) == len(safe_pids):
        return True, "frida-device-kill", failures

    remaining = (
        timeout
        if deadline is None
        else min(timeout, deadline - time.monotonic())
    )
    if remaining <= 0:
        return False, None, failures
    try:
        adb_kill_target_processes(adb, device_id, safe_pids, package, remaining)
        resume_failures = []
        for pid in safe_pids:
            resumed, error = resume_gated_spawn(device, pid)
            if not resumed:
                resume_failures.append(f"Frida resume {pid}: {error}")
        failures.extend(resume_failures)
        if not resume_failures:
            return True, "adb-verified-pid-kill", failures
    except Exception as error:
        failures.append(f"ADB PID kill: {error}")

    remaining = (
        timeout
        if deadline is None
        else min(timeout, deadline - time.monotonic())
    )
    if remaining <= 0:
        return False, None, failures
    try:
        adb_force_stop(adb, device_id, package, timeout=remaining)
        resume_failures = []
        for pid in safe_pids:
            resumed, error = resume_gated_spawn(device, pid)
            if not resumed:
                resume_failures.append(f"Frida resume {pid}: {error}")
        failures.extend(resume_failures)
        if not resume_failures:
            return True, "adb-package-force-stop", failures
        return False, None, failures
    except Exception as error:
        failures.append(f"ADB force-stop: {error}")
        return False, None, failures


def connect_spawn_gating_disabled(device: Any, callback: Any) -> bool:
    try:
        device.on("spawn-gating-disabled", callback)
    except Exception as error:
        emit(
            "device_signal_unavailable",
            signal="spawn-gating-disabled",
            error=str(error),
        )
        return False
    return True


def process_state(adb: str, device_id: str, pid: int) -> str | None:
    result = subprocess.run(
        [
            adb,
            "-s",
            device_id,
            "shell",
            f"su -c 'cat /proc/{pid}/status'",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return None
    for line in result.stdout.splitlines():
        if line.startswith("State:"):
            fields = line.split()
            return fields[1] if len(fields) > 1 else None
    return None


def process_identity(
    adb: str, device_id: str, pid: int, timeout: float | None = None
) -> tuple[str, str] | None:
    """Return cmdline executable and proc start time for PID-reuse checks."""
    result = subprocess.run(
        [
            adb,
            "-s",
            device_id,
            "shell",
            f"su -c 'cat /proc/{pid}/cmdline; echo; cat /proc/{pid}/stat'",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )
    if result.returncode != 0 or "\n" not in result.stdout:
        return None
    cmdline, stat = result.stdout.split("\n", 1)
    process_name = cmdline.split("\0", 1)[0]
    try:
        stat_tail = stat.rsplit(")", 1)[1].split()
        start_time = stat_tail[19]
    except (IndexError, ValueError):
        return None
    if not process_name or not start_time:
        return None
    return process_name, start_time


def is_package_process(process_name: str, package: str) -> bool:
    return process_name == package or process_name.startswith(package + ":")


def seccomp_report_ready(report: dict[str, Any]) -> bool:
    """Require a successful filter and a complete, internally consistent report."""
    fields = ("filter_result", "total_threads", "protected_threads", "failed_threads")
    if any(type(report.get(field)) is not int for field in fields):
        return False
    return (
        report["filter_result"] == 0
        and report["total_threads"] > 0
        and report["protected_threads"] == report["total_threads"]
        and report["failed_threads"] == 0
    )


def extraction_hook_report_ready(report: dict[str, Any]) -> bool:
    """Require the app-specific exception callback on ABIs that need it."""
    arch = report.get("arch")
    required = report.get("exception_handler_required")
    ready = report.get("exception_handler_ready")
    if type(required) is not bool or type(ready) is not bool:
        return False
    if arch == "arm64":
        return required and ready
    if arch in {"arm", "x64"}:
        return not required and not ready
    return False


def suspend_process(
    adb: str, device_id: str, pid: int, package: str
) -> tuple[bool, tuple[str, str]]:
    """Group-stop a process and return stop ownership plus its verified identity."""
    identity_before = process_identity(adb, device_id, pid)
    if identity_before is None or not is_package_process(identity_before[0], package):
        raise RuntimeError(
            f"PID {pid} is not a verifiable process for package {package}"
        )
    initial_state = process_state(adb, device_id, pid)
    if initial_state is None:
        raise RuntimeError(f"cannot read state for target PID {pid}")
    if initial_state in {"T", "t"}:
        if process_identity(adb, device_id, pid) != identity_before:
            raise RuntimeError(f"PID {pid} changed identity while checking stop state")
        return False, identity_before

    if process_identity(adb, device_id, pid) != identity_before:
        raise RuntimeError(f"PID {pid} changed identity before it could be suspended")
    adb_signal(adb, device_id, pid, "STOP")
    identity_after = process_identity(adb, device_id, pid)
    if identity_after != identity_before:
        try:
            adb_signal(adb, device_id, pid, "CONT")
        except Exception:
            pass
        raise RuntimeError(f"PID {pid} changed identity while being suspended")
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        state = process_state(adb, device_id, pid)
        if state == "T":
            if process_identity(adb, device_id, pid) != identity_before:
                raise RuntimeError(
                    f"PID {pid} changed identity while entering group-stop"
                )
            return True, identity_before
        if state is None:
            raise RuntimeError(f"target PID {pid} exited while being suspended")
        time.sleep(0.01)
    raise RuntimeError(f"target PID {pid} did not enter group-stop state")


def resume_process(
    adb: str, device_id: str, pid: int, expected_identity: tuple[str, str]
) -> None:
    """Resume only the process identity that this controller originally stopped."""
    current_identity = process_identity(adb, device_id, pid)
    if current_identity != expected_identity:
        raise RuntimeError(
            f"PID {pid} changed identity before resume: "
            f"expected {expected_identity!r}, observed {current_identity!r}"
        )
    adb_signal(adb, device_id, pid, "CONT")


def build_source(path: Path, *, prearmed: bool = False) -> str:
    source = path.read_text(encoding="utf-8")
    marker = '"use strict";'
    prefix = (
        "\nvar __FRIDA_GUARD_CONTROLLER__ = true;\n"
        f"var __FRIDA_GUARD_PREARMED__ = {str(prearmed).lower()};\n"
    )
    if source.startswith(marker):
        return marker + prefix + source[len(marker) :]
    return prefix + source


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default=os.environ.get("FRIDA_DEVICE_ID", "CSX0218316004475"))
    parser.add_argument("--package", default=os.environ.get("FRIDA_PACKAGE", "com.swhysc.scyd"))
    parser.add_argument("--mode", choices=("spawn", "attach"), default="attach")
    parser.add_argument("--pid", type=int)
    parser.add_argument("--script", type=Path, required=True)
    parser.add_argument(
        "--guard-script",
        type=Path,
        default=Path(__file__).resolve().parent
        / "src/unpack/engines/frida_seccomp_guard.js",
    )
    parser.add_argument("--adb", default=os.environ.get("ADB", "adb"))
    parser.add_argument("--ready-timeout", type=float, default=20.0)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_.]+", args.package):
        parser.error("--package must be a simple Android package name")
    if args.ready_timeout <= 0:
        parser.error("--ready-timeout must be positive")
    if not args.script.is_file():
        parser.error(f"script does not exist: {args.script}")
    if not args.guard_script.is_file():
        parser.error(f"seccomp bootstrap script does not exist: {args.guard_script}")

    stopped_targets: dict[int, tuple[bool, tuple[str, str]]] = {}
    protected_targets: set[int] = set()

    def resume_stopped_targets() -> bool:
        succeeded = True
        for pid, (owned, identity) in list(stopped_targets.items()):
            if owned and pid in protected_targets:
                for attempt in range(2):
                    try:
                        resume_process(args.adb, args.device, pid, identity)
                        stopped_targets[pid] = (False, identity)
                        emit("process_continued", pid=pid, owner="frida-guard")
                        break
                    except Exception as error:
                        if attempt == 0:
                            time.sleep(0.1)
                            continue
                        emit(
                            "process_continue_error",
                            pid=pid,
                            state=process_state(args.adb, args.device, pid),
                            error=str(error),
                        )
                        succeeded = False
        return succeeded

    try:
        # Connect before deciding which process to guard. Attach mode enables
        # device spawn gating before selecting a main PID from a fresh snapshot.
        import frida

        frida_manager = frida.get_device_manager()
        device = frida_manager.get_device(args.device, timeout=10)
    except Exception as error:
        emit("device_error", device=args.device, error=str(error))
        return 1

    source = build_source(args.script, prearmed=True)
    guard_source = args.guard_script.read_text(encoding="utf-8")
    watchdog_available = has_spawn_gating_watchdog(
        getattr(frida, "__version__", None)
    )
    emit(
        "frida_spawn_gating_watchdog",
        available=watchdog_available,
        deadline_seconds=FRIDA_SPAWN_GATING_WATCHDOG_SECONDS
        if watchdog_available
        else None,
    )
    spawn_events: queue.Queue[tuple[int, str | None, str | None, str] | None] = queue.Queue()
    gated_deadlines: dict[int, SpawnGateDeadline] = {}
    gated_deadlines_lock = threading.Lock()
    sessions: dict[int, Any] = {}
    scripts: dict[int, list[Any]] = {}
    child_gating_sessions: dict[int, Any] = {}
    sessions_lock = threading.RLock()
    primary_state_lock = threading.RLock()
    primary_pid: int | None = None
    primary_resumed = False
    primary_protection_ready = False
    primary_terminated = False
    primary_spawn_source_name: str | None = None
    primary_spawn_error: str | None = None
    primary_spawn_event_name: str | None = None
    primary_deadline: SpawnGateDeadline | None = None
    primary_deadline_at: float | None = None
    primary_ready = threading.Event()
    primary_launch_inflight = threading.Event()
    primary_launch_uncertain = threading.Event()
    primary_resolution_complete = threading.Event()
    primary_deadline_expired = threading.Event()
    primary_cleanup_done = threading.Event()
    spawn_gating_lost = threading.Event()
    shutting_down = threading.Event()
    spawn_gating_complete = False
    frida_manager_close_lock = threading.Lock()
    frida_manager_close_started = False
    frida_manager_close_done = threading.Event()

    def request_frida_manager_close(reason: str, wait_timeout: float = 0.0) -> None:
        nonlocal frida_manager_close_started
        with frida_manager_close_lock:
            should_start = not frida_manager_close_started
            if should_start:
                frida_manager_close_started = True

        if should_start:
            def close_manager() -> None:
                try:
                    frida_manager.close()
                    emit("frida_device_manager_closed", reason=reason)
                except Exception as error:
                    emit(
                        "frida_device_manager_close_failed",
                        reason=reason,
                        error=str(error),
                    )
                finally:
                    frida_manager_close_done.set()

            worker = threading.Thread(
                target=close_manager, name="frida-manager-close", daemon=True
            )
            try:
                worker.start()
            except Exception as error:
                with frida_manager_close_lock:
                    frida_manager_close_started = False
                emit(
                    "frida_device_manager_close_worker_start_failed",
                    reason=reason,
                    error=str(error),
                )
                return

        if wait_timeout > 0 and not frida_manager_close_done.wait(wait_timeout):
            emit(
                "frida_device_manager_close_wait_expired",
                reason=reason,
                wait_seconds=wait_timeout,
            )

    def expire_target_spawn(
        pid: int, source: str, watchdog_cutoff: float
    ) -> None:
        emit(
            "target_spawn_protection_deadline_expired",
            pid=pid,
            source=source,
            deadline_seconds=TARGET_SPAWN_PROTECTION_DEADLINE_SECONDS,
            frida_watchdog_seconds=FRIDA_SPAWN_GATING_WATCHDOG_SECONDS,
        )
        with gated_deadlines_lock:
            pending_pids = target_spawn_expiry_batch(pid, set(gated_deadlines))
        if not pending_pids:
            emit(
                "target_spawn_expiry_already_resolved",
                pid=pid,
                source=source,
            )
            return

        def terminate_before_watchdog() -> None:
            def attempt_termination() -> bool:
                try:
                    terminated, method, failures = terminate_pending_target_spawns(
                        device,
                        args.adb,
                        args.device,
                        args.package,
                        pending_pids,
                        timeout=0.75,
                        deadline=watchdog_cutoff,
                    )
                except Exception as error:
                    terminated, method, failures = False, None, [str(error)]
                if terminated and time.monotonic() < watchdog_cutoff:
                    emit(
                        "pending_target_spawns_terminated_before_frida_watchdog",
                        trigger_pid=pid,
                        source=source,
                        pids=pending_pids,
                        via=method,
                    )
                    return True
                emit(
                    "pending_target_spawn_termination_attempt_failed",
                    trigger_pid=pid,
                    source=source,
                    pids=pending_pids,
                    failures=failures,
                )
                return False

            if not retry_until(
                attempt_termination,
                0.25,
                deadline=watchdog_cutoff,
            ):
                emit(
                    "target_spawn_deadline_termination_failed",
                    trigger_pid=pid,
                    source=source,
                    pids=pending_pids,
                    reason="watchdog safety cutoff elapsed",
                )

        terminate_before_watchdog()

    def take_gate_deadline(pid: int) -> SpawnGateDeadline | None:
        with gated_deadlines_lock:
            return gated_deadlines.pop(pid, None)

    def queue_gated_process(process: Any, source: str) -> None:
        pid = int(process.pid)
        identifier = getattr(process, "identifier", None)
        path = getattr(process, "path", None)
        deadline_start_failed = False
        if (
            requires_spawn_gate_deadline(source, watchdog_available)
            and is_target(args.package, (identifier, path))
        ):
            watchdog_cutoff = (
                time.monotonic()
                + FRIDA_SPAWN_GATING_WATCHDOG_SECONDS
                - FRIDA_WATCHDOG_SAFETY_MARGIN_SECONDS
            )

            def expire_this_spawn(
                process_pid: int = pid,
                event_source: str = source,
                cutoff: float = watchdog_cutoff,
            ) -> None:
                expire_target_spawn(process_pid, event_source, cutoff)

            with gated_deadlines_lock:
                if pid not in gated_deadlines:
                    deadline = SpawnGateDeadline(
                        TARGET_SPAWN_PROTECTION_DEADLINE_SECONDS,
                        expire_this_spawn,
                    )
                    gated_deadlines[pid] = deadline
                    deadline_start_failed = not deadline.armed
            if deadline_start_failed:
                emit(
                    "target_spawn_deadline_timer_start_failed",
                    pid=pid,
                    error=deadline._timer_start_error,
                )
                # The Frida callback thread is already available; perform the
                # bounded cleanup here instead of losing this gated spawn.
                expire_this_spawn()
        spawn_events.put(
            (
                pid,
                identifier,
                path,
                source,
            )
        )

    def on_spawn_added(spawn: Any) -> None:
        queue_gated_process(spawn, "device-spawn-gating")

    def on_child_added(child: Any) -> None:
        queue_gated_process(child, "target-child-gating")

    def on_spawn_gating_disabled(reason: Any) -> None:
        if shutting_down.is_set():
            emit("device_spawn_gating_disabled", reason=str(reason))
            return
        spawn_gating_lost.set()
        emit("device_spawn_gating_lost", reason=str(reason))
        try:
            adb_force_stop(args.adb, args.device, args.package, timeout=0.75)
            emit("package_force_stopped_after_spawn_gating_lost")
        except Exception as error:
            emit("package_force_stop_after_spawn_gating_lost_error", error=str(error))
        primary_ready.set()

    def resume_gated_process(pid: int) -> bool:
        resumed, error = resume_gated_spawn(device, pid)
        if not resumed:
            emit("resume_error", pid=pid, error=error)
        return resumed

    def terminate_gated_process(
        pid: int, reason: str, deadline: float | None = None
    ) -> bool:
        """Keep a failed gated process from running without protection."""
        timeout = bounded_wait_seconds(0.75, deadline)
        if timeout <= 0:
            return False
        killed, frida_error = frida_device_kill(device, pid, timeout=timeout)
        if killed:
            emit("unprotected_process_killed", pid=pid, reason=reason)
            if resume_gated_process(pid):
                emit("dead_gated_spawn_released", pid=pid, reason=reason)
                return True
            emit("dead_gated_spawn_release_failed", pid=pid, reason=reason)
            return False
        emit(
            "frida_kill_error",
            pid=pid,
            reason=reason,
            error=frida_error,
        )
        timeout = bounded_wait_seconds(0.75, deadline)
        if timeout <= 0:
            return False
        try:
            identity = process_identity(
                args.adb, args.device, pid, timeout=timeout
            )
        except Exception as error:
            emit(
                "unprotected_process_identity_error",
                pid=pid,
                reason=reason,
                error=str(error),
            )
            return False
        if identity is None:
            if resume_gated_process(pid):
                emit("dead_gated_spawn_released", pid=pid, reason=reason)
                return True
            emit("dead_gated_spawn_release_failed", pid=pid, reason=reason)
            return False
        if not is_package_process(identity[0], args.package):
            emit(
                "unprotected_process_kill_skipped",
                pid=pid,
                reason=reason,
                current_identity=identity,
            )
            return False
        timeout = bounded_wait_seconds(0.75, deadline)
        if timeout <= 0:
            return False
        try:
            adb_signal(args.adb, args.device, pid, "KILL", timeout=timeout)
            if not resume_gated_process(pid):
                emit("dead_gated_spawn_release_failed", pid=pid, reason=reason)
                return False
            emit("unprotected_process_killed", pid=pid, reason=reason, via="adb")
            return True
        except Exception as adb_error:
            emit(
                "unprotected_process_kill_error",
                pid=pid,
                reason=reason,
                error=str(adb_error),
            )
            return False

    def expire_primary_spawn(pid: int | None) -> None:
        nonlocal primary_terminated, primary_spawn_error
        with primary_state_lock:
            defer_shutdown = should_defer_uncertain_launch_shutdown(
                primary_launch_uncertain, spawn_gating_lost
            )
        if defer_shutdown:
            emit(
                "primary_spawn_deadline_expired_with_uncertain_launch",
                pid=pid,
                action="keep-spawn-gating-active",
            )
            primary_cleanup_done.set()
            return
        try:
            with primary_state_lock:
                primary_deadline_expired.set()
                primary_spawn_error = (
                    "primary process protection exceeded the startup deadline"
                )
                primary_ready.set()
            emit(
                "primary_spawn_protection_deadline_expired",
                pid=pid,
                deadline_seconds=PRIMARY_SPAWN_PROTECTION_DEADLINE_SECONDS,
            )
            termination_deadline = (
                time.monotonic() + PRIMARY_TERMINATION_RETRY_WINDOW_SECONDS
            )

            def attempt_termination() -> bool:
                nonlocal primary_terminated
                with primary_state_lock:
                    if shutting_down.is_set() or primary_terminated:
                        return primary_terminated
                    if primary_launch_uncertain.is_set():
                        return True
                    current_pid, launch_inflight = primary_spawn_state_snapshot(
                        primary_state_lock,
                        lambda: primary_pid,
                        primary_launch_inflight,
                    )
                terminated = False
                force_stopped = False
                cleanup_action = primary_deadline_cleanup_action(
                    current_pid, launch_inflight
                )
                if cleanup_action == "terminate-known-pid":
                    terminated = terminate_gated_process(
                        current_pid,
                        "primary process protection deadline expired",
                        deadline=termination_deadline,
                    )
                elif cleanup_action == "force-stop-package":
                    timeout = bounded_wait_seconds(0.75, termination_deadline)
                    try:
                        if timeout > 0:
                            adb_force_stop(
                                args.adb, args.device, args.package, timeout=timeout
                            )
                            force_stopped = True
                            emit(
                                "primary_package_force_stopped_after_deadline",
                                pid=current_pid,
                            )
                    except Exception as error:
                        emit(
                            "primary_package_force_stop_after_deadline_failed",
                            pid=current_pid,
                            error=str(error),
                        )
                else:
                    emit(
                        "primary_deadline_cleanup_deferred_for_launch",
                        action=cleanup_action,
                    )
                with primary_state_lock:
                    if current_pid is None and launch_inflight:
                        # A late main-process spawn may still arrive; keep
                        # gating armed rather than cancelling the pending launch.
                        primary_terminated = False
                    else:
                        primary_terminated = (
                            primary_terminated or terminated or force_stopped
                        )
                    if primary_terminated:
                        primary_resolution_complete.set()
                        primary_launch_uncertain.clear()
                    return primary_terminated

            retry_until(
                attempt_termination,
                0.5,
                deadline=termination_deadline,
                stop_event=shutting_down,
            )
            with primary_state_lock:
                current_pid, launch_inflight = primary_spawn_state_snapshot(
                    primary_state_lock,
                    lambda: primary_pid,
                    primary_launch_inflight,
                )
                launch_uncertain = primary_launch_uncertain.is_set()
                primary_terminated_now = primary_terminated
            if not primary_terminated_now and not shutting_down.is_set():
                if launch_uncertain:
                    return
                if launch_inflight:
                    emit(
                        "primary_process_termination_retry_deferred_for_launch",
                        retry_window_seconds=PRIMARY_TERMINATION_RETRY_WINDOW_SECONDS,
                    )
                    return
                emit(
                    "primary_process_termination_retry_deadline_expired",
                    pid=current_pid,
                    retry_window_seconds=PRIMARY_TERMINATION_RETRY_WINDOW_SECONDS,
                    launch_still_inflight=launch_inflight,
                )
                if launch_inflight:
                    try:
                        adb_force_stop(
                            args.adb, args.device, args.package, timeout=0.75
                        )
                        emit("primary_package_force_stopped_after_launch_wait")
                    except Exception as error:
                        emit(
                            "primary_package_force_stop_after_launch_wait_failed",
                            error=str(error),
                        )
        finally:
            primary_cleanup_done.set()

    def protect_process(
        pid: int,
        identifier: str | None,
        source_name: str,
        startup_deadline: float | None = None,
    ) -> bool:
        ready = threading.Event()
        ready_record: dict[str, Any] = {}
        hook_ready = threading.Event()
        hook_ready_record: dict[str, Any] = {}
        session = None
        loaded_scripts: list[Any] = []
        child_gating_enabled = False
        try:
            attach_started = time.monotonic()
            emit("process_attach_stage", pid=pid, stage="attach_start", source=source_name)
            session = device.attach(pid)
            emit(
                "process_attach_stage",
                pid=pid,
                stage="attach_complete",
                elapsed_ms=round((time.monotonic() - attach_started) * 1000, 1),
            )
            session.on(
                "detached",
                lambda reason, crash, process_pid=pid: emit(
                    "session_detached", pid=process_pid, reason=reason, crash=crash
                ),
            )
            session.enable_child_gating()
            child_gating_enabled = True
            with sessions_lock:
                child_gating_sessions[pid] = session
            emit("target_child_gating_enabled", pid=pid)

            def on_guard_message(message: dict[str, Any], data: bytes | None) -> None:
                if message.get("type") == "send":
                    payload = message.get("payload")
                    if isinstance(payload, dict) and payload.get("type") == "frida-seccomp-ready":
                        ready_record.update(payload)
                        ready.set()
                        return
                elif message.get("type") == "log":
                    emit("guard_script_log", pid=pid, message=message.get("payload"))
                elif message.get("type") == "error":
                    emit("guard_script_error", pid=pid, message=message)

            guard_script = session.create_script(guard_source, name="frida-seccomp-bootstrap")
            guard_script.on("message", on_guard_message)
            loaded_scripts.append(guard_script)
            with sessions_lock:
                sessions[pid] = session
                scripts[pid] = loaded_scripts
            emit("process_attach_stage", pid=pid, stage="bootstrap_load_start")
            guard_script.load()
            bootstrap_timeout = bounded_wait_seconds(
                args.ready_timeout, startup_deadline
            )
            if not ready.wait(bootstrap_timeout):
                emit(
                    "bootstrap_timeout",
                    pid=pid,
                    source=source_name,
                    timeout_seconds=bootstrap_timeout,
                )
                return False
            emit(
                "protection_ready",
                pid=pid,
                identifier=identifier,
                source=source_name,
                protected_threads=ready_record.get("protected_threads"),
                failed_threads=ready_record.get("failed_threads"),
                total_threads=ready_record.get("total_threads"),
                filter_result=ready_record.get("filter_result"),
                filter_errno=ready_record.get("filter_errno"),
            )
            if not seccomp_report_ready(ready_record):
                return False

            def on_message(message: dict[str, Any], data: bytes | None) -> None:
                if message.get("type") == "send":
                    payload = message.get("payload")
                    if (
                        isinstance(payload, dict)
                        and payload.get("type") == "frida-hook-ready"
                    ):
                        hook_ready_record.update(payload)
                        hook_ready.set()
                        return
                    emit(
                        "script_send",
                        pid=pid,
                        payload=payload,
                        data_size=0 if data is None else len(data),
                    )
                elif message.get("type") == "log":
                    emit(
                        "script_log",
                        pid=pid,
                        level=message.get("level"),
                        message=message.get("payload"),
                    )
                else:
                    emit("script_message", pid=pid, message=message)

            emit("process_attach_stage", pid=pid, stage="main_script_load_start")
            script = session.create_script(source, name="frida-extraction-hook")
            script.on("message", on_message)
            loaded_scripts.append(script)
            with sessions_lock:
                scripts[pid] = loaded_scripts
            script.load()
            hook_timeout = bounded_wait_seconds(args.ready_timeout, startup_deadline)
            if not hook_ready.wait(hook_timeout):
                emit(
                    "hook_readiness_timeout",
                    pid=pid,
                    source=source_name,
                    timeout_seconds=hook_timeout,
                )
                return False
            if not extraction_hook_report_ready(hook_ready_record):
                emit(
                    "hook_readiness_failed",
                    pid=pid,
                    source=source_name,
                    report=hook_ready_record,
                )
                return False
            emit("instrumentation_ready", pid=pid, identifier=identifier, source=source_name)
            if startup_deadline is not None and time.monotonic() >= startup_deadline:
                emit(
                    "primary_spawn_protection_deadline_missed",
                    pid=pid,
                    deadline_seconds=PRIMARY_SPAWN_PROTECTION_DEADLINE_SECONDS,
                )
                return False
            with sessions_lock:
                protected_targets.add(pid)
            return True
        except Exception as error:
            emit("attach_or_load_error", pid=pid, source=source_name, error=str(error))
            with sessions_lock:
                sessions.pop(pid, None)
                scripts.pop(pid, None)
                child_gating_sessions.pop(pid, None)
            if session is not None:
                if child_gating_enabled:
                    try:
                        session.disable_child_gating()
                    except Exception:
                        pass
                try:
                    session.detach()
                except Exception:
                    pass
            return False

    def spawn_worker() -> None:
        nonlocal primary_pid, primary_resumed, primary_protection_ready
        nonlocal primary_terminated, primary_spawn_error
        while True:
            try:
                item = spawn_events.get(timeout=0.2)
            except queue.Empty:
                continue
            if item is None:
                spawn_events.task_done()
                return
            pid, identifier, path, event_source = item
            try:
                with primary_state_lock:
                    is_primary = pid == primary_pid
                    if (
                        not is_primary
                        and is_pending_primary_spawn(
                            args.package, identifier, primary_launch_inflight
                        )
                    ):
                        primary_pid = pid
                        primary_launch_inflight.clear()
                        primary_resolution_complete.clear()
                        is_primary = True
                        primary_ready.clear()
                        primary_spawn_error = None
                        primary_protection_ready = False
                        primary_resumed = False
                        primary_terminated = False
                if is_primary:
                    emit(
                        primary_spawn_event_name or "frida_spawned_pid",
                        pid=pid,
                        package=args.package,
                        launch_method="android-monkey-under-spawn-gating",
                    )
                if not is_target(args.package, (identifier, path)):
                    resume_gated_process(pid)
                    continue
                # Gated process events provide identity before the process runs.
                emit("target_spawn_paused", pid=pid, identifier=identifier, path=path)
                with sessions_lock:
                    already_protected = pid in protected_targets
                if already_protected:
                    process_deadline = take_gate_deadline(pid)
                    deadline_ready = (
                        process_deadline is None or process_deadline.finish()
                    )
                    resumed = deadline_ready and resume_gated_process(pid)
                    if is_primary:
                        with primary_state_lock:
                            primary_protection_ready = True
                            primary_resumed = resumed
                            primary_spawn_error = None if resumed else "could not resume the protected process"
                            if resumed:
                                primary_resolution_complete.set()
                                primary_launch_uncertain.clear()
                            primary_ready.set()
                    continue
                source_name = (
                    primary_spawn_source_name
                    if is_primary and primary_spawn_source_name
                    else event_source
                )
                protection_ready = protect_process(
                    pid,
                    identifier,
                    source_name,
                    startup_deadline=(
                        primary_deadline_at
                        if is_primary and not primary_launch_uncertain.is_set()
                        else None
                    ),
                )
                process_deadline = take_gate_deadline(pid)
                if protection_ready and process_deadline is not None:
                    protection_ready = process_deadline.finish()
                    if not protection_ready:
                        with sessions_lock:
                            protected_targets.discard(pid)
                        emit("target_spawn_protection_deadline_missed", pid=pid)
                if protection_ready and is_primary and primary_deadline is not None:
                    protection_ready = primary_deadline.finish()
                if protection_ready:
                    resumed = resume_gated_process(pid)
                    if is_primary:
                        with primary_state_lock:
                            primary_protection_ready = True
                            primary_resumed = resumed
                            primary_spawn_error = None if resumed else "could not resume the protected process"
                            if resumed:
                                primary_resolution_complete.set()
                                primary_launch_uncertain.clear()
                            primary_ready.set()
                else:
                    terminated = terminate_gated_process(
                        pid, "protection did not become ready"
                    )
                    package_stopped = False
                    if not terminated:
                        try:
                            adb_force_stop(
                                args.adb, args.device, args.package, timeout=0.75
                            )
                            package_stopped = True
                        except Exception as error:
                            emit(
                                "package_force_stop_after_protection_failure_error",
                                pid=pid,
                                error=str(error),
                            )
                    elif process_deadline is not None:
                        process_deadline.cancel()
                    if is_primary and primary_deadline is not None:
                        primary_deadline.cancel()
                    if is_primary:
                        with primary_state_lock:
                            primary_terminated = terminated or package_stopped
                            primary_spawn_error = "primary process protection did not become ready"
                            if primary_terminated:
                                primary_resolution_complete.set()
                                primary_launch_uncertain.clear()
                            primary_ready.set()
            except Exception as error:
                emit("spawn_worker_error", pid=pid, error=str(error))
                terminated = terminate_gated_process(
                    pid, "spawn worker failed before protection completed"
                )
                package_stopped = False
                if not terminated:
                    try:
                        adb_force_stop(
                            args.adb, args.device, args.package, timeout=0.75
                        )
                        package_stopped = True
                    except Exception as force_stop_error:
                        emit("spawn_worker_force_stop_error", error=str(force_stop_error))
                process_deadline = take_gate_deadline(pid)
                if process_deadline is not None:
                    process_deadline.cancel()
                with primary_state_lock:
                    is_primary = pid == primary_pid
                if is_primary and primary_deadline is not None:
                    primary_deadline.cancel()
                if is_primary:
                    with primary_state_lock:
                        primary_terminated = terminated or package_stopped
                        primary_spawn_error = str(error)
                        if primary_terminated:
                            primary_resolution_complete.set()
                            primary_launch_uncertain.clear()
                        primary_ready.set()
            finally:
                spawn_events.task_done()

    def start_worker() -> None:
        nonlocal worker_started
        if not worker_started:
            worker.start()
            worker_started = True

    def start_guarded_spawn(source_name: str, event_name: str) -> int | None:
        nonlocal primary_pid, primary_resumed, primary_protection_ready
        nonlocal primary_terminated
        nonlocal primary_spawn_source_name, primary_spawn_event_name
        nonlocal primary_spawn_error
        nonlocal primary_deadline, primary_deadline_at
        if primary_deadline is not None:
            primary_deadline.cancel()
        with primary_state_lock:
            primary_pid = None
            primary_resumed = False
            primary_protection_ready = False
            primary_terminated = False
            primary_resolution_complete.clear()
            primary_launch_inflight.clear()
            primary_launch_uncertain.clear()
        primary_spawn_source_name = source_name
        primary_spawn_event_name = event_name
        primary_spawn_error = None
        primary_ready.clear()
        primary_deadline_expired.clear()
        primary_cleanup_done.clear()
        if spawn_gating_lost.is_set():
            raise RuntimeError("Frida device spawn gating was disabled unexpectedly")
        emit("guarded_package_launch_started", package=args.package, source=source_name)
        try:
            adb_force_stop(args.adb, args.device, args.package, timeout=2.0)
        except Exception as error:
            raise RuntimeError(
                f"could not stop {args.package} before gated launch: {error}"
            ) from error
        primary_deadline_at = (
            time.monotonic() + PRIMARY_SPAWN_PROTECTION_DEADLINE_SECONDS
        )
        primary_deadline = SpawnGateDeadline(
            PRIMARY_SPAWN_PROTECTION_DEADLINE_SECONDS,
            lambda: expire_primary_spawn(primary_pid),
        )
        if not primary_deadline.armed:
            raise RuntimeError(
                "could not start primary spawn protection deadline; launch aborted"
            )
        with primary_state_lock:
            primary_launch_inflight.set()
        try:
            launch_timeout = bounded_wait_seconds(
                PRIMARY_SPAWN_PROTECTION_DEADLINE_SECONDS,
                primary_deadline_at,
            )
            if launch_timeout <= 0:
                raise TimeoutError("primary launch deadline elapsed before monkey")
            adb_launch_package(
                args.adb,
                args.device,
                args.package,
                timeout=launch_timeout,
            )
            emit("android_package_launch_requested", package=args.package)
        except Exception as error:
            with primary_state_lock:
                current_primary_pid = primary_pid
                primary_resumed_after_error = (
                    current_primary_pid is not None
                    and primary_protection_ready
                    and primary_resumed
                )
                launch_uncertain_preserved = False
                if not primary_resumed_after_error:
                    launch_uncertain_preserved = preserve_uncertain_primary_launch(
                        primary_launch_inflight,
                        primary_launch_uncertain,
                        current_primary_pid,
                        primary_deadline,
                        primary_resolution_complete,
                    )
                primary_resolved_after_error = (
                    not primary_resumed_after_error
                    and not launch_uncertain_preserved
                    and primary_resolution_complete.is_set()
                )
            if primary_resumed_after_error:
                emit(
                    "launch_command_failed_after_primary_was_protected",
                    pid=current_primary_pid,
                    error=str(error),
                )
                if primary_deadline is not None:
                    primary_deadline.cancel()
                primary_deadline = None
                primary_deadline_at = None
                return current_primary_pid
            primary_deadline = None
            primary_deadline_at = None
            if primary_resolved_after_error:
                emit(
                    "primary_launch_command_failed_after_resolution",
                    package=args.package,
                    pid=current_primary_pid,
                    primary_terminated=primary_terminated,
                    error=str(error),
                )
                return None
            emit(
                "primary_launch_outcome_uncertain_guard_retained",
                package=args.package,
                pid=current_primary_pid,
                recovery_owner=uncertain_launch_recovery_owner(
                    current_primary_pid
                ),
                error=str(error),
            )
            return None

        while not primary_ready.wait(0.2):
            if spawn_gating_lost.is_set():
                with primary_state_lock:
                    primary_launch_inflight.clear()
                raise RuntimeError("Frida device spawn gating was disabled unexpectedly")
            if (
                primary_deadline_at is not None
                and time.monotonic() >= primary_deadline_at
            ):
                break
        if not primary_ready.is_set():
            (
                ready_after_wait,
                current_primary_pid,
                launch_uncertain_preserved,
                primary_resolved_after_timeout,
                launch_still_inflight,
            ) = preserve_timed_out_primary_launch(
                primary_state_lock,
                primary_ready,
                lambda: primary_pid,
                primary_launch_inflight,
                primary_launch_uncertain,
                primary_resolution_complete,
                primary_deadline,
            )
            if not ready_after_wait:
                if not launch_uncertain_preserved and primary_deadline is not None:
                    primary_deadline.cancel()
                primary_deadline = None
                primary_deadline_at = None
                emit(
                    (
                        "primary_spawn_not_observed_guard_retained"
                        if launch_uncertain_preserved
                        else "primary_spawn_not_observed_after_resolution"
                    ),
                    package=args.package,
                    pid=current_primary_pid,
                    launch_still_inflight=launch_still_inflight,
                    resolution_complete=primary_resolved_after_timeout,
                    recovery_owner=uncertain_launch_recovery_owner(
                        current_primary_pid
                    ),
                )
                return None
        if spawn_gating_lost.is_set():
            raise RuntimeError("Frida device spawn gating was disabled unexpectedly")
        (
            current_primary_pid,
            current_primary_error,
            launch_uncertain_preserved,
            primary_resolved_after_error,
        ) = primary_spawn_error_snapshot(
            primary_state_lock,
            lambda: primary_pid,
            lambda: primary_spawn_error,
            primary_launch_inflight,
            primary_launch_uncertain,
            primary_resolution_complete,
            primary_deadline,
        )
        if current_primary_error is not None:
            if current_primary_pid is None:
                primary_deadline = None
                primary_deadline_at = None
                emit(
                    (
                        "primary_spawn_failed_guard_retained"
                        if launch_uncertain_preserved
                        else "primary_spawn_failed_after_resolution"
                    ),
                    package=args.package,
                    error=current_primary_error,
                    resolution_complete=primary_resolved_after_error,
                )
                return None
            if current_primary_pid is not None:
                terminated = terminate_gated_process(
                    current_primary_pid, "primary process protection failed"
                )
                if not terminated:
                    try:
                        adb_force_stop(args.adb, args.device, args.package, timeout=0.75)
                        terminated = True
                    except Exception as error:
                        emit("primary_process_force_stop_error", error=str(error))
                if terminated:
                    with primary_state_lock:
                        primary_terminated = True
                        primary_resolution_complete.set()
                        primary_launch_uncertain.clear()
            emit(
                "primary_process_protection_failed_guard_retained",
                pid=current_primary_pid,
                error=current_primary_error,
            )
            return None
        with primary_state_lock:
            current_primary_pid = primary_pid
            current_protection_ready = primary_protection_ready
            current_primary_resumed = primary_resumed
        if (
            current_primary_pid is None
            or not current_protection_ready
            or not current_primary_resumed
        ):
            terminated = False
            if current_primary_pid is not None:
                terminated = terminate_gated_process(
                    current_primary_pid,
                    "primary process did not reach resumed ready state",
                )
                if not terminated:
                    adb_force_stop(args.adb, args.device, args.package, timeout=0.75)
                    terminated = True
            if terminated:
                with primary_state_lock:
                    primary_terminated = True
                    primary_resolution_complete.set()
                    primary_launch_uncertain.clear()
            emit(
                "guarded_package_launch_not_ready_guard_retained",
                pid=current_primary_pid,
            )
            return None
        if primary_deadline is not None:
            primary_deadline.cancel()
        return primary_pid

    def fallback_to_guarded_spawn(old_pid: int | None, reason: str) -> int | None:
        nonlocal primary_pid, primary_resumed, primary_protection_ready
        nonlocal primary_terminated
        emit(
            "attach_fallback_started",
            old_pid=old_pid,
            reason=reason,
        )
        stopped_targets.clear()
        protected_targets.clear()
        while True:
            try:
                item = spawn_events.get_nowait()
            except queue.Empty:
                break
            else:
                if item is not None:
                    pid, identifier, path, _event_source = item
                    if is_target(args.package, (identifier, path)):
                        terminate_gated_process(pid, "discarding stale gated app spawn")
                    else:
                        resume_gated_process(pid)
                spawn_events.task_done()
        return start_guarded_spawn(
            "attach-fallback-spawn", "attach_fallback_spawned_pid"
        )

    def attach_existing_process_group(
        main_pid: int, process_snapshot: list[Any]
    ) -> None:
        target_names: dict[int, str | None] = {main_pid: args.package}
        if main_pid in protected_targets:
            main_ready = True
            emit(
                "process_attach_complete",
                pid=main_pid,
                protection_ready=True,
                source="target-child-gating",
            )
        else:
            try:
                stopped_targets[main_pid] = suspend_process(
                    args.adb, args.device, main_pid, args.package
                )
            except Exception as error:
                fallback_to_guarded_spawn(
                    main_pid, f"could not suspend the requested main process: {error}"
                )
                return

            emit(
                "process_suspended",
                pid=main_pid,
                state=process_state(args.adb, args.device, main_pid),
                owned=stopped_targets[main_pid][0],
            )
            emit("process_attach_start", pid=main_pid, identifier=args.package)
            main_ready = protect_process(main_pid, args.package, "live-attach")
            emit(
                "process_attach_complete",
                pid=main_pid,
                protection_ready=main_ready,
            )
            if not main_ready:
                fallback_to_guarded_spawn(
                    main_pid, "live attach could not establish protection"
                )
                return

        target_pids: set[int] = set()
        for process in process_snapshot:
            identifier = getattr(process, "identifier", None)
            name = getattr(process, "name", None)
            if is_target(args.package, (identifier, name)):
                pid = int(process.pid)
                if pid != main_pid and pid not in protected_targets:
                    target_pids.add(pid)
                    target_names[pid] = identifier or name

        try:
            for pid in sorted(target_pids):
                stopped_targets[pid] = suspend_process(
                    args.adb, args.device, pid, args.package
                )
                emit(
                    "process_suspended",
                    pid=pid,
                    state=process_state(args.adb, args.device, pid),
                    owned=stopped_targets[pid][0],
                )

            for pid in sorted(target_pids):
                emit(
                    "process_attach_start",
                    pid=pid,
                    identifier=target_names.get(pid),
                )
                sibling_ready = protect_process(
                    pid, target_names.get(pid), "live-attach"
                )
                emit(
                    "process_attach_complete",
                    pid=pid,
                    protection_ready=sibling_ready,
                )
                if not sibling_ready:
                    raise RuntimeError(
                        f"could not establish protection for app PID {pid}"
                    )
        except Exception as error:
            fallback_to_guarded_spawn(
                main_pid,
                f"could not protect the existing app process group: {error}",
            )
            return

        if not resume_stopped_targets():
            fallback_to_guarded_spawn(
                main_pid, "could not resume the protected existing process group"
            )

    device.on("child-added", on_child_added)
    device.on("spawn-added", on_spawn_added)
    connect_spawn_gating_disabled(device, on_spawn_gating_disabled)
    worker = threading.Thread(target=spawn_worker, name="frida-guard-spawns", daemon=True)
    worker_started = False
    try:
        start_worker()
        enable_device_spawn_gating(device)
        spawn_gating_complete = True
        if args.mode == "spawn":
            start_guarded_spawn(
                "android-launch-through-spawn-gating", "frida_spawned_pid"
            )
        else:
            # Gate new app launches before selecting a main PID from a fresh
            # snapshot. Target app sessions also gate their own child processes.
            try:
                process_snapshot = device.enumerate_processes()
            except Exception as error:
                fallback_to_guarded_spawn(
                    None if args.pid is None else int(args.pid),
                    f"could not enumerate app processes: {error}",
                )
            else:
                if args.pid is None:
                    main_candidates = [
                        process
                        for process in process_snapshot
                        if getattr(process, "identifier", None) == args.package
                        or (
                            getattr(process, "identifier", None) is None
                            and getattr(process, "name", None) == args.package
                        )
                    ]
                    if not main_candidates:
                        fallback_to_guarded_spawn(
                            None,
                            f"no running main process for {args.package} was found",
                        )
                        main_pid = None
                    else:
                        main_candidates.sort(key=lambda process: int(process.pid))
                        if len(main_candidates) > 1:
                            emit(
                                "multiple_main_processes_found",
                                pids=[int(process.pid) for process in main_candidates],
                            )
                        main_pid = int(main_candidates[0].pid)
                else:
                    main_pid = int(args.pid)
                    if not any(int(process.pid) == main_pid for process in process_snapshot):
                        fallback_to_guarded_spawn(
                            main_pid,
                            f"PID {main_pid} is absent from the Frida process snapshot",
                        )
                        main_pid = None

                if main_pid is not None:
                    attach_existing_process_group(main_pid, process_snapshot)


        emit(
            "guard_running",
            mode=args.mode,
            package=args.package,
            attached_pids=sorted(sessions),
            device_spawn_gating=spawn_gating_complete,
            target_child_gating_pids=sorted(child_gating_sessions),
            primary_launch_inflight=primary_launch_inflight.is_set(),
            primary_launch_uncertain=primary_launch_uncertain.is_set(),
            instruction=(
                "Launch outcome is uncertain; guard remains active for a late app spawn. "
                "Ctrl-C waits for pending launch protection to resolve; press Ctrl-C again "
                "to force teardown."
                if primary_launch_uncertain.is_set()
                else "Press Ctrl-C to detach the guard"
            ),
        )
        while True:
            if spawn_gating_lost.is_set():
                raise RuntimeError("Frida device spawn gating was disabled unexpectedly")
            time.sleep(1)
    except KeyboardInterrupt:
        interrupted_launch_preserved = preserve_interrupted_primary_launch(
            primary_state_lock,
            primary_launch_inflight,
            primary_launch_uncertain,
            lambda: primary_pid,
            primary_resolution_complete,
            primary_deadline,
        )
        if interrupted_launch_preserved:
            primary_deadline = None
            primary_deadline_at = None
            emit(
                "primary_launch_interrupted_outcome_uncertain_guard_retained",
                package=args.package,
                pid=primary_pid,
                recovery_owner=uncertain_launch_recovery_owner(primary_pid),
            )
        emit(
            "guard_stopping",
            primary_launch_uncertain=primary_launch_uncertain.is_set(),
        )
    except Exception as error:
        emit("guard_error", error=str(error))
        if not spawn_gating_complete:
            try:
                adb_force_stop(args.adb, args.device, args.package)
                emit("package_force_stopped_after_spawn_gating_error")
            except Exception as force_stop_error:
                emit(
                    "package_force_stop_after_spawn_gating_error",
                    error=str(force_stop_error),
                )
        return 1
    finally:
        if primary_launch_uncertain.is_set():
            emit(
                "guard_shutdown_deferred_for_uncertain_launch",
                package=args.package,
                pid=primary_pid,
                recovery_owner=uncertain_launch_recovery_owner(primary_pid),
                instruction=(
                    "waiting for the gated launch to resolve; press Ctrl-C "
                    "again to force teardown"
                ),
            )
        while should_defer_uncertain_launch_shutdown(
            primary_launch_uncertain, spawn_gating_lost
        ):
            try:
                time.sleep(0.5)
            except KeyboardInterrupt:
                emit(
                    "guard_shutdown_forced_with_uncertain_launch",
                    package=args.package,
                    pid=primary_pid,
                    warning="pending launch may run without hooks after teardown",
                )
                break
        shutting_down.set()
        if primary_deadline is not None:
            primary_deadline.cancel()
        if (
            spawn_gating_complete
            and not worker_started
            and spawn_events.unfinished_tasks
        ):
            try:
                adb_force_stop(args.adb, args.device, args.package)
                emit("unserviced_gated_spawns_force_stopped")
            except Exception as error:
                emit("unserviced_gated_spawns_force_stop_error", error=str(error))
        unprotected_stops = []
        unprotected_stops = [
            pid
            for pid, (owned, _identity) in stopped_targets.items()
            if owned and pid not in protected_targets
        ]
        if args.mode == "attach" and unprotected_stops:
            try:
                adb_force_stop(args.adb, args.device, args.package)
                stopped_targets.clear()
                emit(
                    "unprotected_process_group_force_stopped",
                    pids=unprotected_stops,
                )
            except Exception as error:
                emit(
                    "unprotected_process_group_force_stop_error",
                    pids=unprotected_stops,
                    error=str(error),
                )
        resume_stopped_targets()
        if primary_pid is not None and not primary_resumed:
            if primary_protection_ready:
                try:
                    device.resume(primary_pid)
                    primary_resumed = True
                    emit("process_resumed_after_error", pid=primary_pid)
                except Exception as error:
                    emit(
                        "process_resume_after_error_failed",
                        pid=primary_pid,
                        error=str(error),
                    )
            elif not primary_terminated:
                if not terminate_gated_process(
                    primary_pid, "controller exited before protection was ready"
                ):
                    try:
                        adb_force_stop(args.adb, args.device, args.package)
                    except Exception as error:
                        emit("primary_process_force_stop_error", error=str(error))
        for event_name, callback in (
            ("child-added", on_child_added),
            ("spawn-added", on_spawn_added),
            ("spawn-gating-disabled", on_spawn_gating_disabled),
        ):
            try:
                device.off(event_name, callback)
            except Exception:
                pass
        if worker_started:
            drain_deadline = time.monotonic() + args.ready_timeout * 2 + 10.0
            while spawn_events.unfinished_tasks and time.monotonic() < drain_deadline:
                time.sleep(0.05)
            if spawn_events.unfinished_tasks:
                emit(
                    "spawn_queue_not_drained",
                    pending=spawn_events.unfinished_tasks,
                )
                try:
                    adb_force_stop(args.adb, args.device, args.package)
                    emit("pending_app_children_force_stopped")
                except Exception as error:
                    emit("pending_app_children_force_stop_error", error=str(error))
        spawn_events.put(None)
        if worker_started:
            worker.join(timeout=5)
        if child_gating_sessions:
            try:
                pending_children = device.enumerate_pending_children()
            except Exception as error:
                pending_children = []
                emit("pending_child_enumeration_error", error=str(error))
            for child in pending_children:
                pid = int(child.pid)
                identifier = getattr(child, "identifier", None)
                path = getattr(child, "path", None)
                if is_target(args.package, (identifier, path)):
                    if pid in protected_targets:
                        resume_gated_process(pid)
                    elif not terminate_gated_process(
                        pid, "controller stopped with an unprotected app child gated"
                    ):
                        try:
                            adb_force_stop(args.adb, args.device, args.package)
                        except Exception as error:
                            emit("pending_app_child_force_stop_error", error=str(error))
                else:
                    resume_gated_process(pid)
            for session in child_gating_sessions.values():
                try:
                    session.disable_child_gating()
                except Exception:
                    pass
        if spawn_gating_complete:
            try:
                pending_spawns = device.enumerate_pending_spawn()
            except Exception as error:
                pending_spawns = []
                emit("pending_spawn_enumeration_error", error=str(error))
            for spawn in pending_spawns:
                pid = int(spawn.pid)
                identifier = getattr(spawn, "identifier", None)
                path = getattr(spawn, "path", None)
                if is_target(args.package, (identifier, path)):
                    if pid in protected_targets:
                        resume_gated_process(pid)
                    elif not terminate_gated_process(
                        pid, "controller stopped with an unprotected app spawn gated"
                    ):
                        try:
                            adb_force_stop(args.adb, args.device, args.package)
                        except Exception as error:
                            emit("pending_app_spawn_force_stop_error", error=str(error))
                else:
                    resume_gated_process(pid)
            try:
                device.disable_spawn_gating()
                emit("device_spawn_gating_disable_requested")
            except Exception as error:
                emit("device_spawn_gating_disable_error", error=str(error))
        with sessions_lock:
            active_sessions = list(sessions.values())
        for session in active_sessions:
            try:
                session.detach()
            except Exception:
                pass
        request_frida_manager_close("guard shutdown", wait_timeout=0.75)
    return 0


if __name__ == "__main__":
    sys.exit(main())
