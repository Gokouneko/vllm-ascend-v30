# SPDX-License-Identifier: Apache-2.0
"""Recheck per-shape PCP numerics and use fresh, balanced trials for dynamic admission."""

import signal

import launch_g3


def main(argv=None):
    launch_g3.main(argv, experiment="G4R", description=__doc__)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    main()
