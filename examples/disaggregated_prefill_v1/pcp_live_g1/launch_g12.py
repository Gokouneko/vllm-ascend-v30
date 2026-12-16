# SPDX-License-Identifier: Apache-2.0
"""Replay layer 0 o_proj on D, optionally verifying against B2 and actual D/H execution."""

from __future__ import annotations

import signal
import sys

import launch_g1


def main(argv=None):
    from g12_compare import add_controls, baseline

    launch_g1.run_replay(
        argv,
        version="G1.2",
        description=__doc__,
        worker_cls="g12_worker.G12Worker",
        baseline=baseline,
        add_controls=add_controls,
    )


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
