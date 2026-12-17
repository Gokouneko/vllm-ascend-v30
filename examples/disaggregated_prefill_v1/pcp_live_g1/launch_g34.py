# SPDX-License-Identifier: Apache-2.0
"""Separate PCP accuracy diagnosis from paired TPOT measurements at 4096 by 16."""

import signal

import launch_g3


def main(argv=None):
    launch_g3.main(argv, experiment="G3.4", description=__doc__)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    main()
