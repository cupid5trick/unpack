from __future__ import annotations

import shlex
import subprocess
import threading
import time
import unittest
from unittest.mock import Mock, patch

from frida_guard import (
    FRIDA_SPAWN_GATING_WATCHDOG_SECONDS,
    FRIDA_WATCHDOG_SAFETY_MARGIN_SECONDS,
    SpawnGateDeadline,
    TARGET_SPAWN_PROTECTION_DEADLINE_SECONDS,
    adb_launch_package,
    adb_kill_target_process,
    adb_kill_target_processes,
    bounded_wait_seconds,
    connect_spawn_gating_disabled,
    enable_device_spawn_gating,
    extraction_hook_report_ready,
    frida_device_kill,
    has_spawn_gating_watchdog,
    is_package_process,
    is_pending_primary_spawn,
    is_primary_package_process,
    primary_deadline_cleanup_action,
    primary_spawn_error_snapshot,
    primary_spawn_state_snapshot,
    preserve_timed_out_primary_launch,
    preserve_interrupted_primary_launch,
    preserve_uncertain_primary_launch,
    process_identity,
    requires_spawn_gate_deadline,
    resume_gated_spawn,
    retry_until,
    resume_process,
    seccomp_report_ready,
    should_defer_uncertain_launch_shutdown,
    suspend_process,
    terminate_pending_target_spawns,
    target_spawn_expiry_batch,
    uncertain_launch_recovery_owner,
)


class ObservedLock:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.entry_lock = threading.Lock()
        self.entries = 0
        self.second_entry = threading.Event()

    def __enter__(self) -> None:
        with self.entry_lock:
            self.entries += 1
            if self.entries == 2:
                self.second_entry.set()
        self.lock.acquire()

    def __exit__(self, *_args: object) -> None:
        self.lock.release()


class GatedPackageLaunchTests(unittest.TestCase):
    def test_matches_main_process_but_not_named_app_services(self) -> None:
        self.assertTrue(
            is_primary_package_process("com.example.app", "com.example.app")
        )
        self.assertFalse(
            is_primary_package_process("com.example.app", "com.example.app:push")
        )
        self.assertFalse(is_primary_package_process("com.example.app", None))

    def test_late_main_spawn_remains_primary_while_launch_is_uncertain(self) -> None:
        launch_inflight = threading.Event()
        launch_uncertain = threading.Event()
        preserve_uncertain_primary_launch(
            launch_inflight, launch_uncertain, None, None
        )

        self.assertTrue(launch_inflight.is_set())
        self.assertTrue(launch_uncertain.is_set())
        self.assertTrue(
            is_pending_primary_spawn(
                "com.example.app", "com.example.app", launch_inflight
            )
        )
        self.assertFalse(
            is_pending_primary_spawn(
                "com.example.app", "com.example.app:push", launch_inflight
            )
        )

    def test_uncertain_spawn_does_not_clear_known_primary_classification(self) -> None:
        launch_inflight = threading.Event()
        launch_uncertain = threading.Event()
        deadline = Mock()
        preserve_uncertain_primary_launch(
            launch_inflight, launch_uncertain, 123, deadline
        )

        self.assertFalse(launch_inflight.is_set())
        self.assertTrue(launch_uncertain.is_set())
        deadline.cancel.assert_called_once_with()

    def test_resolved_launch_error_does_not_restore_uncertain_state(self) -> None:
        launch_inflight = threading.Event()
        launch_uncertain = threading.Event()
        resolution_complete = threading.Event()
        deadline = Mock()
        resolution_complete.set()

        preserved = preserve_uncertain_primary_launch(
            launch_inflight,
            launch_uncertain,
            123,
            deadline,
            resolution_complete,
        )

        self.assertFalse(preserved)
        self.assertFalse(launch_inflight.is_set())
        self.assertFalse(launch_uncertain.is_set())
        deadline.cancel.assert_not_called()

    def test_error_snapshot_waits_for_locked_resolution_before_preserving_state(
        self,
    ) -> None:
        state_lock = ObservedLock()
        launch_inflight = threading.Event()
        launch_uncertain = threading.Event()
        resolution_complete = threading.Event()
        deadline = Mock()
        launch_inflight.set()
        primary_pid: int | None = None
        primary_error: str | None = None
        worker_holds_lock = threading.Event()
        release_worker = threading.Event()
        result: list[tuple[int | None, str | None, bool, bool]] = []

        def finish_primary_resolution() -> None:
            nonlocal primary_error
            with state_lock:
                worker_holds_lock.set()
                if not release_worker.wait(1):
                    raise TimeoutError("worker state lock was not released")
                primary_error = "primary process was terminated"
                resolution_complete.set()

        worker = threading.Thread(target=finish_primary_resolution)
        worker.start()
        self.assertTrue(worker_holds_lock.wait(1))

        def capture_error_state() -> None:
            result.append(
                primary_spawn_error_snapshot(
                    state_lock,
                    lambda: primary_pid,
                    lambda: primary_error,
                    launch_inflight,
                    launch_uncertain,
                    resolution_complete,
                    deadline,
                )
            )

        snapshot = threading.Thread(target=capture_error_state)
        snapshot.start()
        self.assertTrue(state_lock.second_entry.wait(1))
        release_worker.set()
        worker.join(1)
        snapshot.join(1)

        self.assertFalse(worker.is_alive())
        self.assertFalse(snapshot.is_alive())
        self.assertEqual(
            result, [(None, "primary process was terminated", False, True)]
        )
        self.assertFalse(launch_uncertain.is_set())
        deadline.cancel.assert_not_called()

    def test_timeout_snapshot_rechecks_ready_after_worker_resolution(self) -> None:
        state_lock = ObservedLock()
        primary_ready = threading.Event()
        launch_inflight = threading.Event()
        launch_uncertain = threading.Event()
        resolution_complete = threading.Event()
        deadline = Mock()
        launch_inflight.set()
        primary_pid: int | None = None
        worker_holds_lock = threading.Event()
        release_worker = threading.Event()
        result: list[tuple[bool, int | None, bool, bool, bool]] = []

        def finish_primary_resolution() -> None:
            nonlocal primary_pid
            with state_lock:
                worker_holds_lock.set()
                if not release_worker.wait(1):
                    raise TimeoutError("worker state lock was not released")
                primary_pid = 123
                launch_inflight.clear()
                primary_ready.set()
                resolution_complete.set()

        worker = threading.Thread(target=finish_primary_resolution)
        worker.start()
        self.assertTrue(worker_holds_lock.wait(1))
        self.assertFalse(primary_ready.is_set())

        def capture_timeout_state() -> None:
            result.append(
                preserve_timed_out_primary_launch(
                    state_lock,
                    primary_ready,
                    lambda: primary_pid,
                    launch_inflight,
                    launch_uncertain,
                    resolution_complete,
                    deadline,
                )
            )

        snapshot = threading.Thread(target=capture_timeout_state)
        snapshot.start()
        self.assertTrue(state_lock.second_entry.wait(1))
        release_worker.set()
        worker.join(1)
        snapshot.join(1)

        self.assertFalse(worker.is_alive())
        self.assertFalse(snapshot.is_alive())
        self.assertEqual(result, [(True, 123, False, True, False)])
        self.assertFalse(launch_uncertain.is_set())
        deadline.cancel.assert_not_called()

    def test_interrupted_unresolved_launch_keeps_gating_classification(self) -> None:
        launch_inflight = threading.Event()
        launch_uncertain = threading.Event()
        resolution_complete = threading.Event()
        deadline = Mock()
        launch_inflight.set()

        self.assertTrue(
            preserve_interrupted_primary_launch(
                threading.RLock(),
                launch_inflight,
                launch_uncertain,
                lambda: None,
                resolution_complete,
                deadline,
            )
        )
        self.assertTrue(launch_inflight.is_set())
        self.assertTrue(launch_uncertain.is_set())
        deadline.cancel.assert_called_once_with()

    def test_timeout_wakeup_does_not_claim_launch_resolution(self) -> None:
        launch_inflight = threading.Event()
        launch_uncertain = threading.Event()
        primary_ready = threading.Event()
        resolution_complete = threading.Event()
        deadline = Mock()
        launch_inflight.set()
        # expire_primary_spawn sets primary_ready before it attempts cleanup.
        primary_ready.set()

        self.assertTrue(
            preserve_interrupted_primary_launch(
                threading.RLock(),
                launch_inflight,
                launch_uncertain,
                lambda: None,
                resolution_complete,
                deadline,
            )
        )
        self.assertTrue(launch_inflight.is_set())
        self.assertTrue(launch_uncertain.is_set())
        deadline.cancel.assert_called_once_with()

    def test_ready_event_with_unresolved_pid_keeps_gating(self) -> None:
        launch_inflight = threading.Event()
        launch_uncertain = threading.Event()
        primary_ready = threading.Event()
        resolution_complete = threading.Event()
        deadline = Mock()
        primary_ready.set()

        self.assertTrue(
            preserve_interrupted_primary_launch(
                threading.RLock(),
                launch_inflight,
                launch_uncertain,
                lambda: 123,
                resolution_complete,
                deadline,
            )
        )
        self.assertTrue(launch_uncertain.is_set())
        deadline.cancel.assert_called_once_with()

    def test_resolved_primary_does_not_defer_shutdown(self) -> None:
        launch_inflight = threading.Event()
        launch_uncertain = threading.Event()
        resolution_complete = threading.Event()
        deadline = Mock()
        launch_inflight.set()
        resolution_complete.set()

        self.assertFalse(
            preserve_interrupted_primary_launch(
                threading.RLock(),
                launch_inflight,
                launch_uncertain,
                lambda: 123,
                resolution_complete,
                deadline,
            )
        )
        self.assertFalse(launch_uncertain.is_set())
        deadline.cancel.assert_not_called()

    def test_interrupted_primary_worker_is_allowed_to_finish_protection(self) -> None:
        launch_inflight = threading.Event()
        launch_uncertain = threading.Event()
        resolution_complete = threading.Event()
        deadline = Mock()

        self.assertTrue(
            preserve_interrupted_primary_launch(
                threading.RLock(),
                launch_inflight,
                launch_uncertain,
                lambda: 123,
                resolution_complete,
                deadline,
            )
        )
        self.assertFalse(launch_inflight.is_set())
        self.assertTrue(launch_uncertain.is_set())
        deadline.cancel.assert_called_once_with()

    def test_spawn_snapshot_waits_for_atomic_pid_and_inflight_transition(self) -> None:
        state_lock = ObservedLock()
        launch_inflight = threading.Event()
        launch_inflight.set()
        pid: int | None = None
        writer_holds_lock = threading.Event()
        release_writer = threading.Event()
        result: list[tuple[int | None, bool]] = []

        def get_pid() -> int | None:
            return pid

        def update_spawn_state() -> None:
            nonlocal pid
            with state_lock:
                writer_holds_lock.set()
                if not release_writer.wait(1):
                    raise TimeoutError("spawn writer lock was not released")
                pid = 123
                launch_inflight.clear()

        writer_thread = threading.Thread(target=update_spawn_state)
        writer_thread.start()
        self.assertTrue(writer_holds_lock.wait(1))

        snapshot_thread = threading.Thread(
            target=lambda: result.append(
                primary_spawn_state_snapshot(
                    state_lock, get_pid, launch_inflight
                )
            )
        )
        snapshot_thread.start()
        self.assertTrue(state_lock.second_entry.wait(1))
        release_writer.set()
        writer_thread.join(1)
        snapshot_thread.join(1)

        self.assertFalse(writer_thread.is_alive())
        self.assertFalse(snapshot_thread.is_alive())
        self.assertEqual(result, [(123, False)])
        self.assertEqual(
            primary_deadline_cleanup_action(*result[0]), "terminate-known-pid"
        )

    def test_uncertain_launch_recovery_stays_with_observed_spawn_worker(self) -> None:
        self.assertEqual(uncertain_launch_recovery_owner(123), "spawn-worker")
        self.assertEqual(
            uncertain_launch_recovery_owner(None), "device-spawn-gating"
        )

    def test_deadline_cleanup_waits_for_a_launch_that_can_still_arrive(self) -> None:
        self.assertEqual(
            primary_deadline_cleanup_action(None, True), "wait-for-spawn-event"
        )
        self.assertEqual(
            primary_deadline_cleanup_action(123, True), "terminate-known-pid"
        )
        self.assertEqual(
            primary_deadline_cleanup_action(None, False), "force-stop-package"
        )

    def test_shutdown_waits_only_while_spawn_gating_is_still_active(self) -> None:
        launch_uncertain = threading.Event()
        spawn_gating_lost = threading.Event()
        launch_uncertain.set()

        self.assertTrue(
            should_defer_uncertain_launch_shutdown(
                launch_uncertain, spawn_gating_lost
            )
        )
        spawn_gating_lost.set()
        self.assertFalse(
            should_defer_uncertain_launch_shutdown(
                launch_uncertain, spawn_gating_lost
            )
        )

    def test_launches_package_through_android_monkey(self) -> None:
        with patch(
            "frida_guard.subprocess.run", return_value=Mock(returncode=0)
        ) as run:
            adb_launch_package("adb", "device-1", "com.example.app", timeout=5)

        self.assertEqual(
            run.call_args.args[0],
            [
                "adb",
                "-s",
                "device-1",
                "shell",
                "monkey",
                "-p",
                "com.example.app",
                "1",
            ],
        )
        self.assertEqual(run.call_args.kwargs["timeout"], 5)

    def test_launch_failure_includes_android_output(self) -> None:
        result = Mock(returncode=1, stderr="No activities found", stdout="")
        with patch("frida_guard.subprocess.run", return_value=result):
            with self.assertRaisesRegex(RuntimeError, "No activities found"):
                adb_launch_package("adb", "device-1", "com.example.app", timeout=5)


class ProcessIdentityTests(unittest.TestCase):
    def test_process_identity_reads_cmdline_and_start_time(self) -> None:
        stat_tail = ["S", *(["0"] * 18), "98765"]
        stdout = (
            "com.swhysc.scyd:push\0--service\0\n"
            "123 (com.swhysc.scyd:push) "
            + " ".join(stat_tail)
            + "\n"
        )
        completed = subprocess.CompletedProcess([], 0, stdout=stdout, stderr="")

        with patch("frida_guard.subprocess.run", return_value=completed):
            self.assertEqual(
                process_identity("adb", "device", 123),
                ("com.swhysc.scyd:push", "98765"),
            )

    def test_package_match_accepts_main_and_named_processes(self) -> None:
        self.assertTrue(is_package_process("com.swhysc.scyd", "com.swhysc.scyd"))
        self.assertTrue(is_package_process("com.swhysc.scyd:tools", "com.swhysc.scyd"))
        self.assertFalse(is_package_process("com.swhysc.scyd.other", "com.swhysc.scyd"))


class RetryTests(unittest.TestCase):
    def test_retry_until_repeats_without_creating_timer_threads(self) -> None:
        attempts = 0

        def attempt() -> bool:
            nonlocal attempts
            attempts += 1
            return attempts == 2

        with patch(
            "frida_guard.threading.Timer.start",
            side_effect=AssertionError("retry must not create a timer thread"),
        ):
            self.assertTrue(retry_until(attempt, 0.001))

        self.assertEqual(attempts, 2)

    def test_retry_until_stops_at_deadline(self) -> None:
        attempts = 0

        def attempt() -> bool:
            nonlocal attempts
            attempts += 1
            return False

        deadline = time.monotonic() + 0.01
        self.assertFalse(retry_until(attempt, 0.002, deadline=deadline))
        self.assertGreater(attempts, 1)
        self.assertLess(time.monotonic(), deadline + 0.02)

    def test_deadline_timer_start_failure_is_reported_unarmed(self) -> None:
        expired = Mock()
        with patch(
            "frida_guard.threading.Timer.start",
            side_effect=RuntimeError("thread limit reached"),
        ):
            deadline = SpawnGateDeadline(1, expired)

        self.assertFalse(deadline.armed)
        self.assertFalse(deadline.finish())
        expired.assert_not_called()


class DeviceSpawnGatingTests(unittest.TestCase):
    def test_device_gating_avoids_process_enumeration_and_zygote_attach(self) -> None:
        device = Mock()
        device.enumerate_processes.side_effect = AssertionError(
            "Frida process enumeration is unavailable on this device"
        )

        with patch("frida_guard.emit"):
            enable_device_spawn_gating(device)

        device.enable_spawn_gating.assert_called_once_with()
        device.attach.assert_not_called()
        device.enumerate_processes.assert_not_called()

    def test_watchdog_signal_subscription_is_optional_on_older_frida(self) -> None:
        device = Mock()
        device.on.side_effect = ValueError("unknown signal")

        with patch("frida_guard.emit") as emit:
            self.assertFalse(connect_spawn_gating_disabled(device, Mock()))

        emit.assert_called_once()
        self.assertEqual(emit.call_args.args[0], "device_signal_unavailable")

    def test_watchdog_signal_subscription_works_when_available(self) -> None:
        device = Mock()
        callback = Mock()

        self.assertTrue(connect_spawn_gating_disabled(device, callback))

        device.on.assert_called_once_with("spawn-gating-disabled", callback)

    def test_device_gating_failure_aborts_with_context(self) -> None:
        device = Mock()
        device.enable_spawn_gating.side_effect = RuntimeError("backend unavailable")

        with self.assertRaisesRegex(RuntimeError, "device spawn gating: backend unavailable"):
            enable_device_spawn_gating(device)

    def test_suspend_refuses_pid_that_does_not_match_package(self) -> None:
        with (
            patch("frida_guard.process_identity", return_value=("com.other.app", "1")),
            patch("frida_guard.adb_signal") as signal,
        ):
            with self.assertRaisesRegex(RuntimeError, "not a verifiable process"):
                suspend_process("adb", "device", 123, "com.swhysc.scyd")
        signal.assert_not_called()

    def test_suspend_stops_only_the_same_verified_process(self) -> None:
        identity = ("com.swhysc.scyd", "98765")
        with (
            patch("frida_guard.process_identity", side_effect=[identity] * 4),
            patch("frida_guard.process_state", side_effect=["R", "T"]),
            patch("frida_guard.adb_signal") as signal,
        ):
            self.assertEqual(
                suspend_process("adb", "device", 123, "com.swhysc.scyd"),
                (True, identity),
            )
        signal.assert_called_once_with("adb", "device", 123, "STOP")

    def test_suspend_rejects_pid_reuse_while_waiting_for_group_stop(self) -> None:
        identity = ("com.swhysc.scyd", "98765")
        reused_identity = ("com.other.app", "12345")
        with (
            patch(
                "frida_guard.process_identity",
                side_effect=[identity, identity, identity, reused_identity],
            ),
            patch("frida_guard.process_state", side_effect=["R", "T"]),
            patch("frida_guard.adb_signal") as signal,
        ):
            with self.assertRaisesRegex(RuntimeError, "changed identity while entering"):
                suspend_process("adb", "device", 123, "com.swhysc.scyd")
        signal.assert_called_once_with("adb", "device", 123, "STOP")

    def test_suspend_rechecks_identity_for_pre_stopped_process(self) -> None:
        identity = ("com.swhysc.scyd", "98765")
        with (
            patch("frida_guard.process_identity", side_effect=[identity, identity]),
            patch("frida_guard.process_state", return_value="T"),
            patch("frida_guard.adb_signal") as signal,
        ):
            self.assertEqual(
                suspend_process("adb", "device", 123, "com.swhysc.scyd"),
                (False, identity),
            )
        signal.assert_not_called()

    def test_suspend_rejects_reused_pid_for_pre_stopped_process(self) -> None:
        identity = ("com.swhysc.scyd", "98765")
        reused_identity = ("com.other.app", "12345")
        with (
            patch(
                "frida_guard.process_identity",
                side_effect=[identity, reused_identity],
            ),
            patch("frida_guard.process_state", return_value="T"),
            patch("frida_guard.adb_signal") as signal,
        ):
            with self.assertRaisesRegex(RuntimeError, "changed identity"):
                suspend_process("adb", "device", 123, "com.swhysc.scyd")
        signal.assert_not_called()


class ProcessResumeTests(unittest.TestCase):
    def test_resume_rechecks_identity_before_signaling(self) -> None:
        expected_identity = ("com.swhysc.scyd", "98765")
        reused_identity = ("com.other.app", "12345")
        with (
            patch("frida_guard.process_identity", return_value=reused_identity),
            patch("frida_guard.adb_signal") as signal,
        ):
            with self.assertRaisesRegex(RuntimeError, "changed identity before resume"):
                resume_process("adb", "device", 123, expected_identity)
        signal.assert_not_called()

    def test_resume_signals_the_verified_process(self) -> None:
        identity = ("com.swhysc.scyd", "98765")
        with (
            patch("frida_guard.process_identity", return_value=identity),
            patch("frida_guard.adb_signal") as signal,
        ):
            resume_process("adb", "device", 123, identity)
        signal.assert_called_once_with("adb", "device", 123, "CONT")


class SpawnGateDeadlineTests(unittest.TestCase):
    def test_target_deadline_uses_watchdog_budget_after_safety_margin(self) -> None:
        self.assertEqual(
            TARGET_SPAWN_PROTECTION_DEADLINE_SECONDS,
            FRIDA_SPAWN_GATING_WATCHDOG_SECONDS
            - FRIDA_WATCHDOG_SAFETY_MARGIN_SECONDS,
        )

    def test_readiness_wait_is_capped_by_shared_deadline(self) -> None:
        deadline = time.monotonic() + 0.05
        self.assertLessEqual(bounded_wait_seconds(20.0, deadline), 0.05)
        self.assertEqual(bounded_wait_seconds(0.1, None), 0.1)
        self.assertEqual(bounded_wait_seconds(20.0, time.monotonic() - 1), 0.0)

    def test_expiry_does_not_terminate_a_newer_gated_spawn(self) -> None:
        self.assertEqual(target_spawn_expiry_batch(3325, {3325, 3432}), [3325])
        self.assertEqual(target_spawn_expiry_batch(3325, {3432}), [])

    def test_resume_gated_spawn_clears_the_frida_pending_entry(self) -> None:
        device = Mock()
        self.assertEqual(resume_gated_spawn(device, 5531), (True, None))
        device.resume.assert_called_once_with(5531)

    def test_resume_gated_spawn_reports_a_failed_acknowledgement(self) -> None:
        device = Mock()
        device.resume.side_effect = RuntimeError("stale pending spawn")
        self.assertEqual(
            resume_gated_spawn(device, 5531), (False, "stale pending spawn")
        )

    def test_deadline_can_be_completed_before_expiry(self) -> None:
        expired = Mock()
        deadline = SpawnGateDeadline(60, expired)

        self.assertTrue(deadline.finish())
        expired.assert_not_called()

    def test_expired_deadline_cannot_be_marked_ready(self) -> None:
        expired = Mock()
        deadline = SpawnGateDeadline(0.01, expired)
        time.sleep(0.05)

        self.assertFalse(deadline.finish())
        expired.assert_called_once()

    def test_frida_watchdog_version_boundary(self) -> None:
        self.assertFalse(has_spawn_gating_watchdog("16.7.19"))
        self.assertFalse(has_spawn_gating_watchdog("17.15.2"))
        self.assertTrue(has_spawn_gating_watchdog("17.16.0"))
        self.assertTrue(has_spawn_gating_watchdog("17.27.6"))

    def test_short_deadline_only_applies_to_unsolicited_device_spawns(self) -> None:
        self.assertTrue(requires_spawn_gate_deadline("device-spawn-gating", True))
        self.assertFalse(requires_spawn_gate_deadline("frida-device-spawn-gating", True))
        self.assertFalse(requires_spawn_gate_deadline("target-child-gating", True))
        self.assertFalse(requires_spawn_gate_deadline("device-spawn-gating", False))

    def test_deadline_pid_kill_checks_the_package_cmdline_on_device(self) -> None:
        completed = subprocess.CompletedProcess([], 0, stdout="", stderr="")
        with patch("frida_guard.subprocess.run", return_value=completed) as run:
            adb_kill_target_process("adb", "device", 123, "com.example.app", 1.5)

        command = run.call_args.args[0][-1]
        self.assertIn("for pid in 123", command)
        self.assertIn("/proc/$pid/cmdline", command)
        self.assertIn("com.example.app", command)
        self.assertIn('kill -KILL "$pid"', command)
        self.assertEqual(run.call_args.kwargs["timeout"], 1.5)

    def test_deadline_batch_kill_checks_each_pid_and_shell_syntax(self) -> None:
        completed = subprocess.CompletedProcess([], 0, stdout="", stderr="")
        with patch("frida_guard.subprocess.run", return_value=completed) as run:
            adb_kill_target_processes(
                "adb", "device", [321, 123, 321], "com.example.app", 1.5
            )

        command = run.call_args.args[0][-1]
        remote_script = shlex.split(command)[2]
        subprocess.run(["sh", "-n", "-c", remote_script], check=True)
        self.assertIn("for pid in 123 321", remote_script)
        self.assertIn("/proc/$pid/cmdline", remote_script)
        self.assertIn('"$package"|"$package":*|"$package "*', remote_script)
        self.assertIn('kill -KILL "$pid"', remote_script)
        self.assertEqual(run.call_args.kwargs["timeout"], 1.5)

    def test_deadline_uses_frida_kill_before_adb(self) -> None:
        device = Mock()
        with (
            patch("frida_guard.adb_kill_target_processes") as adb_kill,
            patch("frida_guard.adb_force_stop") as force_stop,
        ):
            terminated, method, failures = terminate_pending_target_spawns(
                device, "adb", "device", "com.example.app", [123], 0.75
            )

        self.assertTrue(terminated)
        self.assertEqual(method, "frida-device-kill")
        self.assertEqual(failures, [])
        device.kill.assert_called_once_with(123)
        device.resume.assert_called_once_with(123)
        adb_kill.assert_not_called()
        force_stop.assert_not_called()

    def test_timed_out_frida_kill_is_not_started_again_for_same_pid(self) -> None:
        device = Mock()
        blocked = threading.Event()
        device.kill.side_effect = lambda _pid: blocked.wait()
        try:
            killed, error = frida_device_kill(device, 123, timeout=0.01)
            self.assertFalse(killed)
            self.assertIn("timed out", error or "")

            killed, error = frida_device_kill(device, 123, timeout=0.01)
            self.assertFalse(killed)
            self.assertIn("already in progress", error or "")
            device.kill.assert_called_once_with(123)
        finally:
            blocked.set()

    def test_worker_start_failure_falls_back_to_adb_termination(self) -> None:
        device = Mock()
        with (
            patch(
                "frida_guard.threading.Thread.start",
                side_effect=RuntimeError("thread limit reached"),
            ),
            patch(
                "frida_guard.adb_kill_target_processes",
                side_effect=RuntimeError("ADB PID kill unavailable"),
            ),
            patch("frida_guard.adb_force_stop") as force_stop,
        ):
            terminated, method, failures = terminate_pending_target_spawns(
                device, "adb", "device", "com.example.app", [123], 0.75
            )

        self.assertTrue(terminated)
        self.assertEqual(method, "adb-package-force-stop")
        self.assertIn("could not start Frida kill worker", failures[0])
        force_stop.assert_called_once_with(
            "adb", "device", "com.example.app", timeout=0.75
        )

    def test_deadline_retries_adb_force_stop_after_frida_and_pid_kill_fail(self) -> None:
        device = Mock()
        device.kill.side_effect = RuntimeError("Frida channel unavailable")
        with (
            patch(
                "frida_guard.adb_kill_target_processes",
                side_effect=RuntimeError("ADB shell unavailable"),
            ),
            patch("frida_guard.adb_force_stop") as force_stop,
        ):
            terminated, method, failures = terminate_pending_target_spawns(
                device, "adb", "device", "com.example.app", [123], 0.75
            )

        self.assertTrue(terminated)
        self.assertEqual(method, "adb-package-force-stop")
        self.assertEqual(len(failures), 2)
        force_stop.assert_called_once_with(
            "adb", "device", "com.example.app", timeout=0.75
        )

    def test_deadline_reports_when_all_termination_paths_fail(self) -> None:
        device = Mock()
        device.kill.side_effect = RuntimeError("Frida channel unavailable")
        with (
            patch(
                "frida_guard.adb_kill_target_processes",
                side_effect=RuntimeError("ADB shell unavailable"),
            ),
            patch(
                "frida_guard.adb_force_stop",
                side_effect=RuntimeError("ActivityManager unavailable"),
            ),
        ):
            terminated, method, failures = terminate_pending_target_spawns(
                device, "adb", "device", "com.example.app", [123], 0.75
            )

        self.assertFalse(terminated)
        self.assertIsNone(method)
        self.assertEqual(len(failures), 3)

    def test_expired_watchdog_cutoff_skips_all_termination_methods(self) -> None:
        device = Mock()
        with (
            patch("frida_guard.adb_kill_target_processes") as adb_kill,
            patch("frida_guard.adb_force_stop") as force_stop,
        ):
            terminated, method, failures = terminate_pending_target_spawns(
                device,
                "adb",
                "device",
                "com.example.app",
                [123],
                0.75,
                deadline=time.monotonic() - 0.01,
            )

        self.assertFalse(terminated)
        self.assertIsNone(method)
        self.assertIn("watchdog safety deadline elapsed", failures[0])
        device.kill.assert_not_called()
        adb_kill.assert_not_called()
        force_stop.assert_not_called()

    def test_watchdog_cutoff_caps_each_fallback_timeout(self) -> None:
        device = Mock()
        device.kill.side_effect = RuntimeError("Frida channel unavailable")
        cutoff = time.monotonic() + 0.2
        with (
            patch(
                "frida_guard.adb_kill_target_processes",
                side_effect=RuntimeError("ADB shell unavailable"),
            ) as adb_kill,
            patch(
                "frida_guard.adb_force_stop",
                side_effect=RuntimeError("ActivityManager unavailable"),
            ) as force_stop,
        ):
            terminated, method, _ = terminate_pending_target_spawns(
                device,
                "adb",
                "device",
                "com.example.app",
                [123],
                0.75,
                deadline=cutoff,
            )

        self.assertFalse(terminated)
        self.assertIsNone(method)
        self.assertLessEqual(adb_kill.call_args.args[-1], 0.2)
        self.assertLessEqual(force_stop.call_args.kwargs["timeout"], 0.2)

    def test_multi_pid_frida_kills_reserve_time_for_adb_fallbacks(self) -> None:
        device = Mock()
        clock = [0.0]

        def time_out_frida_kill(_device: object, _pid: int, timeout: float):
            clock[0] += timeout
            return False, "Frida channel unavailable"

        with (
            patch(
                "frida_guard.frida_device_kill",
                side_effect=time_out_frida_kill,
            ) as frida_kill,
            patch("frida_guard.time.monotonic", side_effect=lambda: clock[0]),
            patch(
                "frida_guard.adb_kill_target_processes",
                side_effect=RuntimeError("ADB PID kill unavailable"),
            ),
            patch("frida_guard.adb_force_stop") as force_stop,
        ):
            terminated, method, _ = terminate_pending_target_spawns(
                device,
                "adb",
                "device",
                "com.example.app",
                [123, 124, 125],
                0.75,
                deadline=2.0,
            )

        self.assertTrue(terminated)
        self.assertEqual(method, "adb-package-force-stop")
        self.assertEqual(frida_kill.call_count, 3)
        self.assertTrue(
            all(call.args[2] <= 0.75 / 3 for call in frida_kill.call_args_list)
        )
        force_stop.assert_called_once()


class SeccompReportTests(unittest.TestCase):
    def test_ready_requires_successful_complete_thread_coverage(self) -> None:
        report = {
            "filter_result": 0,
            "total_threads": 8,
            "protected_threads": 8,
            "failed_threads": 0,
        }
        self.assertTrue(seccomp_report_ready(report))

    def test_failed_filter_with_unavailable_thread_count_is_not_ready(self) -> None:
        report = {
            "filter_result": -1,
            "total_threads": 0,
            "protected_threads": 0,
            "failed_threads": 0,
        }
        self.assertFalse(seccomp_report_ready(report))

    def test_incomplete_or_inconsistent_thread_report_is_not_ready(self) -> None:
        self.assertFalse(seccomp_report_ready({"filter_result": 0, "failed_threads": 0}))
        self.assertFalse(
            seccomp_report_ready(
                {
                    "filter_result": 0,
                    "total_threads": 8,
                    "protected_threads": 7,
                    "failed_threads": 0,
                }
            )
        )


class ExtractionHookReportTests(unittest.TestCase):
    def test_arm64_requires_exception_callback(self) -> None:
        self.assertTrue(
            extraction_hook_report_ready(
                {
                    "arch": "arm64",
                    "exception_handler_required": True,
                    "exception_handler_ready": True,
                }
            )
        )
        self.assertFalse(
            extraction_hook_report_ready(
                {
                    "arch": "arm64",
                    "exception_handler_required": True,
                    "exception_handler_ready": False,
                }
            )
        )

    def test_other_supported_architectures_do_not_claim_arm64_callback(self) -> None:
        for arch in ("arm", "x64"):
            with self.subTest(arch=arch):
                self.assertTrue(
                    extraction_hook_report_ready(
                        {
                            "arch": arch,
                            "exception_handler_required": False,
                            "exception_handler_ready": False,
                        }
                    )
                )

    def test_malformed_or_unknown_architecture_report_is_not_ready(self) -> None:
        self.assertFalse(extraction_hook_report_ready({}))
        self.assertFalse(
            extraction_hook_report_ready(
                {
                    "arch": "arm64",
                    "exception_handler_required": 1,
                    "exception_handler_ready": True,
                }
            )
        )
        self.assertFalse(
            extraction_hook_report_ready(
                {
                    "arch": "unknown",
                    "exception_handler_required": False,
                    "exception_handler_ready": False,
                }
            )
        )


if __name__ == "__main__":
    unittest.main()
