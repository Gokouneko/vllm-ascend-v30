# SPDX-License-Identifier: Apache-2.0
"""Time four fixed append PCP geometries and two native controls per group."""

import signal

import launch_g3


def main(argv=None):
    launch_g3.main(argv, experiment="G4F", description=__doc__)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    main()
