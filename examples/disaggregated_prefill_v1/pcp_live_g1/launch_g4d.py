# SPDX-License-Identifier: Apache-2.0
"""Isolate H-only and full removal of padding in live append PCP."""

import signal

import launch_g3


def main(argv=None):
    launch_g3.main(argv, experiment="G4D", description=__doc__)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    main()
