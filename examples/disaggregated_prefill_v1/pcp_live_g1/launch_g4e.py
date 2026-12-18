# SPDX-License-Identifier: Apache-2.0
"""Screen MLP row layouts on one input, then check frozen gate and down projections on two inputs."""

import signal

import launch_g3


def main(argv=None):
    launch_g3.main(argv, experiment="G4E", description=__doc__)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    main()
