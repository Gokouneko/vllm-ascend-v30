# SPDX-License-Identifier: Apache-2.0
"""Persist each distinct logical tensor only once in a fresh G4D run."""

from __future__ import annotations

import hashlib

import torch
from g1_verify import require


def persist(store, tensor, *, logits=False):
    # D is the only writer. Content addressing also keeps repeats and identical B1/L shards inexpensive.
    store.mkdir(exist_ok=True)
    data = tensor.detach().cpu().contiguous()
    if logits:
        require(data.ndim == 1 and data.is_floating_point(), "Expected one append logits vector")
        array = data.float().numpy()
    else:
        require(data.dtype == torch.bfloat16, "Expected BF16 mixed state")
        array = data.view(torch.int16).numpy()
    key = hashlib.sha256(array).hexdigest()
    target = store / f"{key}.bin"
    if not target.exists():
        with target.open("xb") as stream:
            array.tofile(stream)
    require(target.stat().st_size == array.nbytes, "Truncated G4D tensor")
    return key
