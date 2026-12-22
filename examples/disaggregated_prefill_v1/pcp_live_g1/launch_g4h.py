# SPDX-License-Identifier: Apache-2.0
"""Compare live append PCP admission with a forced split and two native controls."""

import signal

import launch_g3


def main(argv=None):
    launch_g3.main(argv, experiment="G4H", description=__doc__)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    main()
