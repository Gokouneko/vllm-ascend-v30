# SPDX-License-Identifier: Apache-2.0
"""Measure frozen append PCP against native execution on two new input streams."""

import signal

import launch_g3


def main(argv=None):
    launch_g3.main(argv, experiment="G4C", description=__doc__)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    main()
