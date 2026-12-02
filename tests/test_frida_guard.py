from __future__ import annotations

import shlex
import subprocess
import threading
import time
import unittest
from unittest.mock import Mock, patch

from frida_guard import (
    BoundedCall,
    SpawnGateDeadline,
    adb_kill_target_process,
    adb_kill_target_processes,
    bounded_wait_seconds,
    connect_spawn_gating_disabled,
    enable_device_spawn_gating,
    extraction_hook_report_ready,
    frida_device_kill,
    has_spawn_gating_watchdog,
    is_package_process,
    process_identity,
    requires_spawn_gate_deadline,
    retry_until,
    resume_process,
    seccomp_report_ready,
    suspend_process,
    terminate_late_spawn,
    terminate_pending_target_spawns,
)


class BoundedCallTests(unittest.TestCase):
    def test_completed_call_returns_result_without_late_cleanup(self) -> None:
        cleanup = Mock()
        cancel = Mock()
        call = BoundedCall(lambda: 42, cleanup, on_timeout=cancel)
        call.start()

        completed, result, error = call.wait(1)

        self.assertTrue(completed)
        self.assertEqual(result, 42)
        self.assertIsNone(error)
        cleanup.assert_not_called()
        cancel.assert_not_called()

    def test_timed_out_call_runs_cleanup_when_result_arrives_late(self) -> None:
        release = threading.Event()
        cleanup = Mock()
        cancel = Mock()
        cancel_called = threading.Event()

        def cancel_operation() -> None:
            cancel()
            cancel_called.set()

        def return_late() -> int:
            release.wait()
            return 42

        call = BoundedCall(return_late, cleanup, on_timeout=cancel_operation)
        call.start()

        completed, result, error = call.wait(0.01)
        self.assertFalse(completed)
        self.assertIsNone(result)
        self.assertIsNone(error)
        self.assertTrue(cancel_called.wait(1))
        cancel.assert_called_once_with()

        release.set()
        self.assertTrue(call.wait_for_completion(1))
        self.assertTrue(call.wait_for_late_cleanup(1))
        cleanup.assert_called_once_with(42, None)

    def test_timed_out_call_passes_late_exception_to_cleanup(self) -> None:
        release = threading.Event()
        cleanup = Mock()

        def fail_late() -> int:
            release.wait()
            raise RuntimeError("spawn failed")

        call = BoundedCall(fail_late, cleanup)
        call.start()
        self.assertFalse(call.wait(0.01)[0])

        release.set()
        self.assertTrue(call.wait_for_late_cleanup(1))
        self.assertIsInstance(cleanup.call_args.args[1], RuntimeError)
        self.assertEqual(str(cleanup.call_args.args[1]), "spawn failed")

    def test_timeout_cancellation_failure_does_not_prevent_timeout_result(self) -> None:
        release = threading.Event()

        def block() -> None:
            release.wait()

        cancel = Mock(side_effect=RuntimeError("cancel failed"))
        cancel_called = threading.Event()

        def fail_cancel() -> None:
            try:
                cancel()
            finally:
                cancel_called.set()

        call = BoundedCall(block, Mock(), on_timeout=fail_cancel)
        call.start()

        with patch("frida_guard.emit") as emit:
            emit_called = threading.Event()
            emit.side_effect = lambda *args, **kwargs: emit_called.set()
            self.assertEqual(call.wait(0.01), (False, None, None))
            self.assertTrue(cancel_called.wait(1))
            self.assertTrue(emit_called.wait(1))

        cancel.assert_called_once_with()
        emit.assert_called_once_with(
            "bounded_call_timeout_cancel_failed", error="cancel failed"
        )
        release.set()

    def test_blocking_timeout_cancellation_does_not_block_waiter(self) -> None:
        release_operation = threading.Event()
        release_cancel = threading.Event()
        cancel_started = threading.Event()

        def block() -> None:
            release_operation.wait()

        def block_cancel() -> None:
            cancel_started.set()
            release_cancel.wait()

        call = BoundedCall(block, Mock(), on_timeout=block_cancel)
        call.start()

        self.assertEqual(call.wait(0.01), (False, None, None))
        self.assertTrue(cancel_started.wait(1))
        release_cancel.set()
        release_operation.set()


class LateSpawnCleanupTests(unittest.TestCase):
    def test_package_force_stop_has_budget_after_pid_cleanup_stages(self) -> None:
        clock = [100.0]
        force_stop = Mock()

        def spend_pid_cleanup_budget(pid: int, deadline: float) -> bool:
            self.assertEqual(pid, 123)
            self.assertEqual(deadline, 102.75)
            clock[0] += 2.25  # Frida kill, identity check, and PID kill timeouts.
            return False

        with patch("frida_guard.time.monotonic", side_effect=lambda: clock[0]):
            terminated, error = terminate_late_spawn(
                123, spend_pid_cleanup_budget, force_stop
            )

        self.assertTrue(terminated)
        self.assertIsNone(error)
        force_stop.assert_called_once_with(0.75)

    def test_package_force_stop_has_reserved_budget_after_pid_deadline(self) -> None:
        clock = [100.0]
        force_stop = Mock()
        pid_deadlines = []

        def exhaust_budget(pid: int, deadline: float) -> bool:
            pid_deadlines.append(deadline)
            clock[0] = deadline
            return False

        with patch("frida_guard.time.monotonic", side_effect=lambda: clock[0]):
            terminated, error = terminate_late_spawn(123, exhaust_budget, force_stop)

        self.assertTrue(terminated)
        self.assertIsNone(error)
        self.assertEqual(pid_deadlines, [102.75])
        force_stop.assert_called_once_with(0.75)

    def test_package_force_stop_is_skipped_if_pid_cleanup_ignores_its_deadline(self) -> None:
        clock = [100.0]
        force_stop = Mock()

        def overrun_pid_cleanup(pid: int, deadline: float) -> bool:
            clock[0] = 103.5
            return False

        with patch("frida_guard.time.monotonic", side_effect=lambda: clock[0]):
            terminated, error = terminate_late_spawn(
                123, overrun_pid_cleanup, force_stop
            )

        self.assertFalse(terminated)
        self.assertIn("before package force-stop", error or "")
        force_stop.assert_not_called()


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
    def test_readiness_wait_is_capped_by_shared_deadline(self) -> None:
        deadline = time.monotonic() + 0.05
        self.assertLessEqual(bounded_wait_seconds(20.0, deadline), 0.05)
        self.assertEqual(bounded_wait_seconds(0.1, None), 0.1)
        self.assertEqual(bounded_wait_seconds(20.0, time.monotonic() - 1), 0.0)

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
