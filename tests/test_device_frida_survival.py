from __future__ import annotations

import unittest

from device_frida_survival import (
    attach_fallback_pending,
    attach_fallback_pid,
    instrumentation_ready_for_pid,
    proc_stat_state,
)


class ProcStatStateTests(unittest.TestCase):
    def test_reads_process_state_after_parenthesized_command_name(self) -> None:
        stat_line = "24946 (com.swhysc.scyd:worker) Z 1 2 3 4 5"
        self.assertEqual(proc_stat_state(stat_line), "Z")

    def test_rejects_malformed_proc_stat(self) -> None:
        self.assertIsNone(proc_stat_state("not proc stat"))


class AttachFallbackLogTests(unittest.TestCase):
    def test_waits_for_a_replacement_pid_after_live_attach_failure(self) -> None:
        attach_log = (
            '{"event": "attach_or_load_error", "pid": 31547, '
            '"error": "error sending data: Broken pipe"}'
        )
        self.assertTrue(attach_fallback_pending(attach_log, "com.swhysc.scyd"))
        self.assertIsNone(attach_fallback_pid(attach_log, "com.swhysc.scyd"))

    def test_tracks_the_gated_replacement_process(self) -> None:
        attach_log = (
            '{"event": "attach_fallback_started", "old_pid": 31547}\n'
            '{"event": "target_spawn_paused", "pid": 31620, '
            '"identifier": "com.swhysc.scyd", "path": null}'
        )
        self.assertEqual(attach_fallback_pid(attach_log, "com.swhysc.scyd"), 31620)
        self.assertFalse(attach_fallback_pending(attach_log, "com.swhysc.scyd"))

    def test_requires_instrumentation_ready_for_the_selected_pid(self) -> None:
        attach_log = (
            '{"event": "instrumentation_ready", "pid": 31620, '
            '"identifier": "com.swhysc.scyd"}'
        )
        self.assertTrue(instrumentation_ready_for_pid(attach_log, 31620))
        self.assertFalse(instrumentation_ready_for_pid(attach_log, 31547))


if __name__ == "__main__":
    unittest.main()
