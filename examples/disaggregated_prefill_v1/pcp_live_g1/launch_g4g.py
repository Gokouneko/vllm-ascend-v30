# SPDX-License-Identifier: Apache-2.0
"""Time 4096-token PCP against two native controls in each balanced G4G group."""

import signal

import launch_g3


def main(argv=None):
    launch_g3.main(argv, experiment="G4G", description=__doc__)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    main()
