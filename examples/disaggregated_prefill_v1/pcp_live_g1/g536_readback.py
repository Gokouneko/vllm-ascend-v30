# SPDX-License-Identifier: Apache-2.0
"""Avoid retaining a second copy of the entire PCP append on the owner's NPU."""

import torch
from g1_verify import require


class OwnerReferences:
    """Append-only sink for GroupForward._cache, called once per layer after the physical KV write."""

    def __init__(self, cfg, check):
        require(check in ("batched", "no_readback"), "Unexpected G5.36 split readback method")
        self.cfg = cfg
        self.check = check
        self.storage = "cpu" if check == "batched" else "none"
        self.count = 0
        self.pairs = []

    def append(self, pair):
        shape = self.cfg.shape(2 * self.cfg.half)[1:]
        require(
            self.count < self.cfg.layers
            and len(pair) == 2
            and all(x.dtype == torch.bfloat16 and x.shape == shape for x in pair),
            "Invalid G5.36 append K/V pair",
        )
        if self.storage == "cpu":
            # Blocking snapshots on independent audit trials only. Never keep a view of device storage.
            self.pairs.append(tuple(x.detach().to(device="cpu", copy=True) for x in pair))
        self.count += 1

    def retained_tensors(self, layers, audit):
        expected = self.cfg.layers if self.storage == "cpu" else 0
        require(
            self.count == len(layers) == self.cfg.layers
            and audit["check"] == self.check
            and audit["reference_storage"] == self.storage
            and len(self.pairs) == expected
            and all(len(pair) == 2 for pair in self.pairs),
            "Incomplete G5.36 KV references or changed readback policy",
        )
        return 2 * expected

    def verify(self, layers, pages):
        """Read each physical K and V in logical token order immediately before reuse."""
        cfg = self.cfg
        blocks = pages[cfg.prefix // cfg.block :]
        require(
            self.storage == "cpu"
            and len(self.pairs) == len(layers) == cfg.layers
            and blocks.shape == (2 * cfg.half // cfg.block,),
            "Incomplete G5.36 readback",
        )
        for index, (layer, pair) in enumerate(zip(layers, self.pairs)):
            require(len(layer.kv_cache) == len(pair) == 2, "Missing G5.36 K or V during readback")
            for pool, expected in zip(layer.kv_cache, pair):
                if (
                    pool.device != blocks.device
                    or expected.device.type != "cpu"
                    or pool.dtype != expected.dtype
                    or expected.dtype != torch.bfloat16
                    or expected.shape != cfg.shape(2 * cfg.half)[1:]
                ):
                    raise RuntimeError(f"Layer {index} KV readback shape, device or dtype mismatch")
                stored = pool.index_select(0, blocks).flatten(0, 1).cpu()
                if stored.shape != expected.shape or not torch.equal(stored, expected):
                    raise RuntimeError(f"Layer {index} append KV readback mismatch")
