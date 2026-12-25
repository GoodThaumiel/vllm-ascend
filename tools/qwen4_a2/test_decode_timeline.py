# SPDX-License-Identifier: Apache-2.0
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from decode_timeline import Op, anchors, bounds, database, full, gaps, relative


class TestDecodeTimeline(unittest.TestCase):
    def test_same_stream_and_both_durations(self):
        def match(times):
            return bounds(times, 0, 500000, 1500000, 2200000, 4000000, 2, 3)

        self.assertEqual(match({1: [10, 2000010, 3000010]}), (0, 10, 2000010, 3000010))
        self.assertIsNone(match({1: [10, 2000010], 2: [3000010]}))
        self.assertIsNone(match({1: [10, 2000010, 3100010]}))
        self.assertIsNone(match({1: [10, 50000, 2000010, 2050000, 3000010, 3050000]}))
        self.assertEqual(match({1: [10, 2000410, 3000690]})[0], 680)

    def test_overlap_and_launch(self):
        events = [Op(i, j, "GMM", "", False, 0, "") for i, j in [(2, 5), (3, 6), (8, 12)]]
        uncovered, late, mapped, lost = gaps(0, 10, events, [(5, 7)], {2: 1, 8: 8})
        self.assertEqual((uncovered, late, mapped, lost["GMM"]), (3, 2, 3, 3))

    def test_relative_ranks(self):
        group = [
            dict(entry=100, embed=500, v={}, ar=[dict(at=t, done=3000000, wait=w)] * 2)
            for t, w in [(1000000, 1), (2000000, 0)]
        ]
        stats = relative(group)
        self.assertEqual(stats["ar1_start_spread"], 1)
        self.assertEqual(stats["ar2_end_spread"], 0)
        self.assertEqual(stats["ar2_late_ranks"], [1])
        self.assertEqual(stats["ar1_arrival_wait_mae"], 0)

    def test_decode_and_draft(self):
        step = dict(pre=0, n=2, m=8, pad=16, verify=6, shape=[[False, 4]] * 2)
        self.assertTrue(full(step, 2))
        self.assertFalse(full(dict(step, verify=5), 2))
        embed = Op(0, 1, "GatherV2", "", False, 16, "")
        gmm = Op(0, 1, "GroupedMatmul", "", False, 0, "")
        events = [embed] + [gmm] * 8 + [embed, gmm, gmm]
        self.assertEqual(anchors(events, 4, [step]), [0])
        with self.assertRaises(ValueError):
            anchors(events, 4, [dict(step, pad=32)])

    def test_absent_database(self):
        with TemporaryDirectory() as root:
            self.assertIn("missing", database(Path(root))[-1])
