# SPDX-License-Identifier: Apache-2.0
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from mrv2_probe import Probe, full, run, summarize


def shape():
    return dict(n=8, pre=0, m=32, pad=32, verify=24, shape=[(False, 4)] * 8, context=4100)


class ProbeTest(unittest.TestCase):
    def test_branches_and_restore(self):
        for skip in (True, False):
            self.check_branch(skip)

    def check_branch(self, skip):
        log = []
        event = SimpleNamespace(record=lambda: log.append("record"), synchronize=lambda: log.append("wait"))
        indexer = SimpleNamespace(build_qsa_metadata=lambda **kwargs: 22)

        def update():
            if not runner._can_skip_spec_cpu_length_sync():
                runner.num_computed_tokens_event.synchronize()

        def produce():
            if not runner._can_skip_spec_cpu_length_sync():
                runner.num_computed_tokens_event.record()

        def execute():
            runner.prepare_inputs()
            return runner.model_state.prepare_attn()

        runner = SimpleNamespace(
            execute_model=execute,
            execute_model_state=True,
            sample_tokens=produce,
            num_computed_tokens_event=event,
            _update_seq_lens_cpu=update,
            _copy_num_computed_tokens_to_cpu=produce,
            _can_skip_spec_cpu_length_sync=lambda: skip,
            prepare_inputs=lambda: runner._update_seq_lens_cpu(),
            model_state=SimpleNamespace(prepare_attn=lambda: indexer.build_qsa_metadata(k_work_metadata_buffer=1)),
        )
        runner.sample_tokens = lambda: runner._copy_num_computed_tokens_to_cpu()
        probe = Probe(runner, indexer)
        try:
            self.assertEqual(runner.execute_model(), 22)
            runner.sample_tokens()
        finally:
            probe.stack.close()
        self.assertIs(runner.execute_model, execute)
        self.assertIs(runner.num_computed_tokens_event, event)
        data = summarize(probe.rows)
        self.assertEqual(log, [] if skip else ["wait", "record"])
        self.assertEqual(data["forward.wait"][0], int(not skip))
        self.assertEqual(data["sample.record"][0], int(not skip))
        self.assertEqual(data["forward.skip" if skip else "forward.require"][0], 1)
        self.assertEqual(data["forward.qsa_work"], data["forward.qsa"])

    def test_full_decode_only(self):
        self.assertTrue(full(shape()))
        for key in ("n", "pad", "pre", "verify", "m"):
            row = shape()
            row[key] += 1
            self.assertFalse(full(row))

    def test_step_totals(self):
        values = summarize([[("forward", "qsa_plain", 10, 3000, 1000), ("forward", "qsa_work", 20, 7000, 3000)], []])
        self.assertEqual(values["forward.qsa"], [2, 5.0, 5.0, 2.0])
        self.assertEqual(values["forward.qsa_work"][0], 1)

    def test_paired_run(self):
        events = [("forward", "qsa_plain", 0, 3000, 1000), ("forward", "length", 0, 2000, 1000)]

        def rpc(name):
            if name == "q4_enable":
                return [0, 1]
            return [(rank, {} if name == "q4_runtime" else ([[], events], {})) for rank in range(2)]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "plan.json").write_text("{}")
            args = SimpleNamespace(tp=2, out=root, repeats=2, steps=6, input_seed=1)
            run(
                SimpleNamespace(collective_rpc=rpc),
                args,
                lambda *a: None,
                lambda *a: [dict(shape(), pre=1), dict(shape(), forward_ms=[7, 9])],
            )
            data = json.loads((root / "mrv2_tp2.json").read_text())
            self.assertEqual(data["pairs"], [[1, 1, True]] * 2)
            self.assertEqual(data["control_ms"], [9, 9])
            self.assertEqual(data["ranks"]["1"]["timings"]["forward.qsa"][0], 2)
            self.assertEqual(
                [json.loads(x)["enabled"] for x in (root / "steps.jsonl").read_text().splitlines()],
                [False, True, True, False],
            )
