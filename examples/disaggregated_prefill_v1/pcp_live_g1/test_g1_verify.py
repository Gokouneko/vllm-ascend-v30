# SPDX-License-Identifier: Apache-2.0
"""Verify the complete B1/B2/C contract using small synthetic CPU tensors."""

from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import g1_verify as checks


def write(path, data):
    path.write_text(json.dumps(data))


def arm(folder, *, mismatch=False):
    folder.mkdir(exist_ok=True)
    mode = folder.name
    split = mode == "C"
    rows, shadow, history = [], [], []
    for i, length in enumerate([8161, 12288, 12416]):
        turn = ("prime", "append", "reuse")[i]
        prompt = history + [2] * (length - len(history))
        outputs = [1] * 32
        if mismatch and i == 1:
            outputs[3] = 0
        route = "decoder_local" if i else "pd"
        row = dict(
            turn=turn,
            role="append" if i else "warm",
            mode=mode,
            seed=1,
            session=mode,
            initial_route=route,
            final_route=route,
            admission_fallback=False,
            request_id=f"{mode}-{turn}",
            response_id=f"cmpl-{mode}-{i}",
            ok=True,
            round=i + 1,
            prompt_tokens=length,
            n_tokens=32,
            prompt_ids=prompt,
            output_ids=outputs,
            prompt_sha256=checks.digest(prompt),
            output_sha256=checks.digest(outputs),
        )
        rows.append(row)
        history = prompt + outputs
        if i:
            hit = 8192 if i == 1 else 12288
            shadow.append(
                dict(
                    request_id=row["request_id"],
                    round=i + 1,
                    local_hit=hit,
                    start=hit,
                    scheduled=length - hit,
                    prompt=length,
                    block=128,
                    generating_peers=0,
                    reason="candidate" if i == 1 else "short",
                    would_owner=2048 if i == 1 else 128,
                    would_helper=2048 if i == 1 else 0,
                )
            )
    (folder / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    write(folder / "shadow.json", shadow)
    tx, rx = (1174421504, 234885120) if split else (0, 0)
    step = dict(request=rows[1]["response_id"] + "-0-abc", prompt_sha256=rows[1]["prompt_sha256"])
    suffix = checks.digest(rows[1]["prompt_ids"][-2048:])
    write(
        folder / "worker.json",
        dict(
            **step,
            mode=mode,
            pid=1,
            model="/local/qwen",
            calls=58 if split else 0,
            visible="9",
            counts=[2048 if split else 4096] * 28,
            scheduled=4096,
            committed=True,
            prefix_sha256="b" * 64,
            suffix_ids_sha256=suffix,
            vocab_size=4,
            tx_bytes=tx,
            rx_bytes=rx,
        ),
    )
    if split:
        write(
            folder / "helper.json",
            dict(
                **step,
                pid=2,
                visible="10",
                counts=[2048] * 28,
                calls=58,
                helper_model=True,
                model="/local/qwen",
                token_sha256=suffix,
                tx_bytes=rx,
                rx_bytes=tx,
            ),
        )
    (folder / "logits.bin").write_bytes(struct.pack("<4f", 0, 2, 1, float("-inf")))
    for i in range(28):
        (folder / f"layer-{i:02d}.bin").write_bytes(struct.pack("<4H", *[0x3F80] * 4))


class TestG1Verify(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.c = self.out / "C"
        shape = patch.object(checks, "KV_SHAPE", (2, 2, 1, 1))
        shape.start()
        self.addCleanup(shape.stop)
        write(self.out / "config.json", dict(d_device=9, helper_device=10, seed=1, model="/local/qwen"))
        for mode in ("B1", "B2", "C"):
            arm(self.out / mode)

    def test_exact_then_bfloat16_drift(self):
        self.assertEqual(checks.verify(self.out)["status"], "G1_PASS")
        # Last V value of layer 8 changes from BF16 1 to 2.
        (self.c / "layer-08.bin").write_bytes(struct.pack("<4H", 0x3F80, 0x3F80, 0x3F80, 0x4000))
        report = checks.verify(self.out)
        self.assertEqual(report["status"], "G1_REVIEW")
        pair = report["comparisons"]["B1_vs_C"]
        self.assertEqual(pair["first_different_layer"], 8)
        self.assertEqual(pair["layers"][8], dict(first_difference=[1, 1, 0, 0], max_abs=1, relative_l2=0.5))
        json.dumps(report, allow_nan=False)

    def test_first_greedy_mismatch_and_reuse(self):
        arm(self.c, mismatch=True)
        report = checks.verify(self.out)
        self.assertEqual(report["status"], "G1_FAIL")
        pair = report["comparisons"]["B1_vs_C"]
        self.assertEqual(pair["different_prompts"], ["reuse"])
        self.assertEqual(pair["first_greedy_mismatch"], dict(turn="append", index=3, baseline=1, actual=0))

    def test_reference_and_nonfinite_logits(self):
        for row, status in [
            ([0, 3, 1, float("-inf")], "G1_REVIEW"),
            ([4, 1, 0, float("-inf")], "G1_FAIL"),
            ([float("nan"), 3, 0, float("-inf")], "G1_FAIL"),
        ]:
            (self.out / "B2" / "logits.bin").write_bytes(struct.pack("<4f", *row))
            self.assertEqual(checks.verify(self.out)["status"], status)

    def test_evidence_and_scheduler(self):
        for name, edits in [
            ("worker.json", dict(counts=[4096] * 28)),
            ("helper.json", dict(token_sha256="bad")),
            ("worker.json", dict(request="wrong")),
            ("worker.json", dict(committed=False)),
            ("helper.json", dict(rx_bytes=0)),
            ("shadow.json", dict(local_hit=8192)),
        ]:
            path = self.c / name
            data = json.loads(path.read_text())
            (data[1] if name == "shadow.json" else data).update(edits)
            write(path, data)
            self.assertEqual(checks.verify(self.out)["status"], "G1_FAIL")
            arm(self.c)
        (self.c / "layer-27.bin").write_bytes(b"")
        self.assertEqual(checks.verify(self.out)["status"], "G1_FAIL")


if __name__ == "__main__":
    unittest.main()
