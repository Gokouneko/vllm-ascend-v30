# SPDX-License-Identifier: Apache-2.0
"""Run the G5 worker across native, loaded PCP and idle trials on the same helper."""

import importlib
import os
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from g5_plan import save, trial_dir, trials, wake_id, wake_prompt
from g540_client import helper_prompt
from test_g2_worker import WorkerFixture
from test_g531 import _parse
from test_g538 import FLAGS
from test_g540_probe import batch


class TestHelperWorker(WorkerFixture):
    def test_wake_and_active_decode(self):
        module = importlib.import_module("g5_worker")
        root = self.folder.parent
        device = 4
        with patch.object(sys, "path", sys.path[:]):
            spec = vars(_parse(root, *FLAGS, "--g540-load", "--helper-loads", "0,1", "--smoke"))
        save(root / "plan.json", spec)
        worker = module.G5Worker()
        events = []

        def phases(request):
            self.assertEqual(request, "wake")
            events.append("prefix")
            if worker._g540_probe is not None:
                yield True
            events.append("shard")
            worker._g2_done = True

        def native(self, output):
            events.append("decode")

        worker._helper_phases = phases
        with (
            patch.object(Path, "cwd", return_value=root / f"d{device}"),
            patch.dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=str(device)),
            patch.object(module.NPUWorker, "execute_model", native),
        ):
            for trial in trials(spec)[:6]:
                path = trial_dir(root, trial)
                path.mkdir()
                save(root / "current.json", dict(index=trial["index"]))
                events.clear()
                split = trial["mode"] == "C"
                if split:
                    ticket = wake_id(spec, trial, device)
                    req = NS(req_id="wake", prompt_token_ids=wake_prompt(ticket))
                    worker.execute_model(batch(new=[req]))
                    worker.execute_model(batch("wake"))
                    if trial["helper_load"]:
                        self.assertEqual(events, ["decode", "prefix", "decode"])
                        self.assertIsNotNone(worker._g540_pending)
                    else:
                        self.assertEqual(events, ["decode", "prefix", "shard", "decode"])
                if trial["helper_load"]:
                    req = NS(req_id="real", prompt_token_ids=helper_prompt(trial["seed"], device, 0))
                    worker.execute_model(batch(new=[req]))
                    worker.execute_model(batch("real"))
                    self.assertNotIn("shard", events)
                    save(path / "armed.json", {})
                    worker.execute_model(batch("real"))
                    worker.execute_model(batch("real"))
                    self.assertEqual(events[-3:], ["shard" if split else "decode", "decode", "decode"])
                    self.assertEqual(events.count("shard"), int(split))
                    self.assertTrue((path / f"g540-{device}.json").exists())
                self.assertIsNone(worker._g540_pending)
