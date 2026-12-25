# SPDX-License-Identifier: Apache-2.0
"""Verify the two streaming workloads without a model server."""

import hashlib
import io
import json
import unittest
from unittest.mock import patch

import replay


class TestWideReplay(unittest.TestCase):
    def complete(self, content, record):
        line = {
            "usage": {"completion_tokens": 2, "prompt_tokens": 1024},
            "choices": [{"delta": {"content": content}, "finish_reason": "stop"}],
        }
        stream = io.BytesIO(b"data: " + json.dumps(line).encode() + b"\ndata: [DONE]\n")
        with patch.object(replay, "request", return_value=stream) as req:
            result = replay.send(18791, 1, record, None)
        payload = req.call_args.args[2]
        self.assertEqual(payload["temperature"], 0)
        self.assertFalse(payload["chat_template_kwargs"]["enable_thinking"])
        self.assertFalse(payload.get("ignore_eos", False))
        self.assertEqual(result["cap"], payload["max_tokens"])
        return result

    def test_intent(self):
        row = self.complete('{"思考":"说明","意图":" hello "}', [])
        self.assertTrue(row["valid"])
        self.assertEqual(row["intent"], hashlib.sha256(b"hello").hexdigest())
        self.assertEqual(row["cap"], 200)
        for s in ("bad", "[]", '{"思考":"a","意图":"","意图":"b"}'):
            row = self.complete(s, [])
            self.assertFalse(row["valid"])
            self.assertIsNone(row["intent"])

    def test_math(self):
        sample = dict(qid=22, expected="1234", prompt=[], n=1024)
        row = self.complete("Answer is #### 1,234", sample)
        self.assertTrue(row["valid"])
        self.assertEqual(row["qid"], 22)
        self.assertEqual(row["cap"], 500)
        self.assertIsNone(row["intent"])
        self.assertFalse(self.complete("#### -1234", sample)["valid"])
        with self.assertRaisesRegex(RuntimeError, "template mismatch"):
            self.complete("#### 1234", dict(sample, n=1023))
