# SPDX-License-Identifier: Apache-2.0
"""Check 16-stream greedy divergence with contiguous PCP and a decoder o_proj padding control."""

import signal

import launch_g3


def main(argv=None):
    launch_g3.main(argv, g32=True, description=__doc__)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    main()
