# SPDX-License-Identifier: Apache-2.0
"""Compare native and split decode MLP shapes on the same resident append PCP link."""

import signal

import launch_g3


def main(argv=None):
    launch_g3.main(argv, g33=True, description=__doc__)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    main()
