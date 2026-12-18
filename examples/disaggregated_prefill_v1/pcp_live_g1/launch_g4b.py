# SPDX-License-Identifier: Apache-2.0
"""Search and validate compact append projections against the native and full-height controls."""

import signal

import launch_g3


def main(argv=None):
    launch_g3.main(argv, experiment="G4B", description=__doc__)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    main()
