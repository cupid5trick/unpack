from __future__ import annotations

import unittest

from device_frida_survival import proc_stat_state


class ProcStatStateTests(unittest.TestCase):
    def test_reads_process_state_after_parenthesized_command_name(self) -> None:
        stat_line = "24946 (com.swhysc.scyd:worker) Z 1 2 3 4 5"
        self.assertEqual(proc_stat_state(stat_line), "Z")

    def test_rejects_malformed_proc_stat(self) -> None:
        self.assertIsNone(proc_stat_state("not proc stat"))


if __name__ == "__main__":
    unittest.main()
