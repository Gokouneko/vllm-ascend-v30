# SPDX-License-Identifier: Apache-2.0
"""Measure prefix packing separately from the existing synchronized data broadcasts."""

from __future__ import annotations

import hashlib

from g2_bootstrap import engine

packing = engine("prefix")


def shape_and_count(cfg, method):
    if method not in ("indexed", "spans", "packed"):
        raise ValueError("Unknown G5.14 prefix transport")
    shape = cfg.shape(cfg.prefix)
    if method == "packed":
        if cfg.layers % 4:
            raise ValueError("A packed prefix requires complete groups of four layers")
        return (4, *shape), cfg.layers // 4
    return shape, cfg.layers


def _check_sources(part, runs, pages, received, cfg):
    """Compare both span layouts bitwise with independent logical indexing on the owner."""
    import torch
    from g1_split import gather

    if len(part) != len(received):
        raise RuntimeError("G5.14 prefix layer count mismatch")
    for layer, packed in zip(part, received):
        expected = gather(layer.kv_cache, pages).cpu().view(torch.int16)
        single = packing.pack_prefix([layer], runs, cfg)[0].cpu()
        if not torch.equal(packed.view(torch.int16), expected) or not torch.equal(single.view(torch.int16), expected):
            raise RuntimeError("G5.14 prefix bytes differ from indexed K/V")


def transfer_prefix(wire, layers, pages, measure, audit, method):
    import torch
    from g1_split import gather

    cfg = wire.cfg
    shape, count = shape_and_count(cfg, method)
    step = cfg.layers // count
    if wire.warm.calls or (audit and method != "packed"):
        raise ValueError("Invalid G5.14 prefix audit or repeated transfer")
    owner = wire.rank == 0
    runs = ()
    if owner and method != "indexed":
        with measure("gather"):
            runs = packing.page_runs(pages, cfg)
    checksum = hashlib.sha256() if audit else None
    prefixes, verified = [], 0
    for start in range(0, cfg.layers, step):
        with measure("gather"):
            payload = None
            if owner:
                part = layers[start : start + step]
                payload = (
                    gather(part[0].kv_cache, pages)
                    if method == "indexed"
                    else packing.pack_prefix(part, runs, cfg).view(shape)
                )
        with measure("broadcast"):
            packet = wire.warm(0, shape, payload)
        if start == 0:
            first = wire.warm.exchange_ms
        if not owner:
            prefixes.extend(packet.view(step, *cfg.shape(cfg.prefix)).unbind(0))
        if audit:
            with measure("hash"):
                host = packet.cpu()
                if owner:
                    _check_sources(part, runs, pages, host, cfg)
                    verified += step
                checksum.update(host.view(torch.int16).numpy())
                del host
        del payload, packet
    # Capture data traffic before the per-helper acknowledgement broadcasts.
    wire.prefix_stats = dict(
        method=method,
        data_calls=wire.warm.calls,
        data_bytes=wire.warm.tx_bytes if owner else wire.warm.rx_bytes,
        runs=len(runs),
        verified_layers=verified,
        collective_ms=wire.warm.exchange_ms,
        first_collective_ms=first,
    )
    return prefixes, checksum
