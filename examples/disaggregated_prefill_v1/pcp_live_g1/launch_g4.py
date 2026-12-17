# SPDX-License-Identifier: Apache-2.0
"""Calibrate segmented append PCP and let the resident decoder choose on fresh requests."""

import signal

import launch_g3


def main(argv=None):
    launch_g3.main(argv, experiment="G4", description=__doc__)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    main()
