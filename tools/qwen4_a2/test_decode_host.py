# SPDX-License-Identifier: Apache-2.0
import sqlite3
import unittest
from contextlib import closing
from unittest.mock import patch

import decode_host
from decode_host import Call, Trace, by_op, exclusive, load_calls, offsets, single, window


class TestHost(unittest.TestCase):
    def test_exclusive(self):
        events = [
            Call(-10, 90, 1, "parent", "op", None),
            Call(10, 50, 1, "child", "op", None),
            Call(15, 40, 1, "aclrtSynchronizeEvent", "api", 8),
            Call(18, 25, 1, "nested", "api", 10),
            Call(60, 75, 1, "copy", "enq", 12),
        ]
        s, spent, _, gaps = exclusive(events, 0, 100)
        self.assertEqual(spent["op", "parent"], 35)
        self.assertEqual(spent["op", "child"], 15)
        self.assertAlmostEqual(s["sync"] * 1e6, 25)
        self.assertEqual(sum(gaps.values()), 10)
        self.assertEqual(sum(spent.values()), 90)

    def test_queue_ids_and_ns(self):
        with closing(sqlite3.connect(":memory:")) as db:
            db.executescript("""
              CREATE TABLE STRING_IDS(id INTEGER, value TEXT);
              INSERT INTO STRING_IDS VALUES(1,'Enqueue@x'),(2,'Dequeue@x'),(3,'launch');
              CREATE TABLE CONNECTION_IDS(id INTEGER,connectionId INTEGER);
              INSERT INTO CONNECTION_IDS VALUES(3,901),(4,901);
              CREATE TABLE PYTORCH_API(startNs TEXT,endNs TEXT,globalTid INTEGER,name INTEGER,connectionId INTEGER);
              INSERT INTO PYTORCH_API VALUES('1798170439000000001','1798170439000000010',1,1,3),
                    ('1798170439000000020','1798170439000000030',2,2,4);
              CREATE TABLE CANN_API(startNs INTEGER,endNs INTEGER,globalTid INTEGER,name INTEGER,connectionId INTEGER);
              INSERT INTO CANN_API VALUES(1798170439000000021,1798170439000000022,2,3,50);
              CREATE TABLE TASK(startNs INTEGER,connectionId INTEGER,taskType INTEGER,globalTaskId INTEGER);
              CREATE TABLE COMPUTE_TASK_INFO(globalTaskId INTEGER,opType INTEGER);
            """)
            trace = Trace(db)
            self.assertEqual(load_calls(db)[0].start, 1798170439000000001)
            _, api, enqueue = trace.chain((1798170439000000035, 50))
            self.assertEqual(api.name, "launch")
            self.assertEqual(enqueue.link, 901)
            stats = window(trace, 1, 2, 1798170439000000000, 1798170439000000100)
            self.assertEqual(stats["paired"], 1)
            self.assertEqual(stats["queue_avg"], 0.00001)
            db.execute("INSERT INTO CONNECTION_IDS VALUES(3,902)")
            with self.assertRaises(ValueError):
                Trace(db).chain((1798170439000000035, 50))

    def test_rank_offsets_remove_absolute_times(self):
        data = {1: [{"raw": {"entry": 3000}}], 3: [{"raw": {"entry": 5000}}]}
        self.assertEqual(offsets(data), {"entry": [-0.002]})
        self.assertNotIn("raw", data[1][0])

    def test_asymmetry(self):
        def entry(table):
            return {"windows": {"w": {"ops": {"main_api": table}}}}

        ranks = {1: [entry({"copy": [3, 1.2]}), entry({})], 3: [entry({"launch": [1, 2]})]}
        self.assertEqual(by_op(ranks, "w", "main_api"), {"copy": [1.5, 0.6, 0, 0], "launch": [0, 0, 1.0, 2.0]})
        with self.assertRaises(ValueError):
            single([1, 2], "ambiguous")

    def test_default_focus(self):
        with (
            patch("sys.argv", ["host", "/result"]),
            patch("decode_host.Path.read_text", return_value='{"tp":4,"depths":[12],"lengths":[4096],"batches":[8]}'),
            patch("decode_host.Path.exists", return_value=False),
            patch("decode_host.run", side_effect=RuntimeError("stop")) as run,
        ):
            with self.assertRaisesRegex(RuntimeError, "stop"):
                decode_host.main()
            self.assertEqual(run.call_args.args[2:], (12, 4096, 8, [1, 3]))
