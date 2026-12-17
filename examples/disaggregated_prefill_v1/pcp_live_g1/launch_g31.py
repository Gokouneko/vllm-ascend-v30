# SPDX-License-Identifier: Apache-2.0
"""Compare contiguous C and paired head/tail Z layouts on one resident PCP deployment."""

import signal

import launch_g3


def main(argv=None):
    launch_g3.main(argv, g31=True, description=__doc__)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    main()
