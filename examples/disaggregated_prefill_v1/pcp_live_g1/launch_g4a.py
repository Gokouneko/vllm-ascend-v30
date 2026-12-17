# SPDX-License-Identifier: Apache-2.0
"""Compare live native and aligned append projections under a mixed decode load."""

import signal

import launch_g3


def main(argv=None):
    launch_g3.main(argv, experiment="G4A", description=__doc__)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    main()
