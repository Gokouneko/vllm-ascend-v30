# SPDX-License-Identifier: Apache-2.0
"""Repeat G4H native controls and forced PCP at 4096 x 16 after 33 received tokens."""

import signal

import launch_g3


def main(argv=None):
    launch_g3.main(argv, experiment="G4I", description=__doc__)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    main()
