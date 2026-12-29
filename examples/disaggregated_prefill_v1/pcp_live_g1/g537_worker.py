# SPDX-License-Identifier: Apache-2.0
"""Serve independent append requests while one set of decoder streams stays live."""

from g1_verify import require
from g1_worker import save
from g536_worker import G536Worker
from g537_plan import APPEND_OUTPUT


class G537Worker(G536Worker):
    def _warm(self, folder, plan, model, request, metadata):
        super()._warm(folder, plan, model, request, metadata)
        self._branch_index = 0
        self._branches = []
        self._g2_folder = folder / "event-00"

    def _decoded(self):
        load = self._g2_plan["background"]
        return self._g536_record["after"].get(str(load + 1), {}).get("replays", 0)

    def _advance(self, output):
        """Release audit snapshots before the next request can evict the suffix."""
        step = self._g2_step
        trial = self._trials[self._index]
        if self._branch_index + 1 == trial["injections"]:
            return
        require(step.sampled and step.record["committed"], "Incomplete G5.37 branch")
        if len(self._branches) == self._branch_index:
            # G5.36 checks at reuse. Earlier branches have no reuse turn, so check
            # them at the first decode following their own mixed forward.
            step.check_commit()
            self._branches.append((step.folder, step.record))
        if not output.scheduled_new_reqs:
            return
        require(
            self._decoded() == (self._branch_index + 1) * (APPEND_OUTPUT - 1),
            "New G5.37 branch before the previous decode completed",
        )
        self._branch_index += 1
        self._g2_folder = self._g2_root / f"event-{self._branch_index:02d}"
        require((self._g2_folder / "armed.json").is_file(), "Unarmed G5.37 branch")
        if step.split:
            self._wire.next_branch(trial["prefix_audit"])
            self._g2_channel = self._wire.hot
        self._g2_step = None

    def _execute_selected(self, active, output, *args, **kwargs):
        if active and self._rank == 0 and self._g2_step is not None and output.total_num_scheduled_tokens:
            try:
                self._advance(output)
            except Exception as exc:
                self._abort(error=str(exc), stage="branch")
                raise
        return super()._execute_selected(active, output, *args, **kwargs)

    def _reuse(self, step, req, size):
        k = self._trials[self._index]["injections"]
        require(
            len(self._branches) == self._branch_index == k - 1 and self._decoded() == k * (APPEND_OUTPUT - 1),
            "Missing G5.37 branch or exact decode replay",
        )
        super()._reuse(step, req, size)
        # Keep disk writes off the background decode path. One group lifecycle
        # covers all branches and is recorded on the last step only.
        for folder, record in self._branches:
            save(folder / "worker.json", record)
        self._branches = []
