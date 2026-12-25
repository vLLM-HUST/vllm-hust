# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run a dedicated foreground Supervisor as a Linux child subreaper."""

import ctypes
import os
import sys


def main() -> None:
    if not sys.platform.startswith("linux") or len(sys.argv) != 3:
        raise SystemExit(
            "usage: python supervise.py /path/to/supervisord /path/to/config.ini"
        )
    prog, config = sys.argv[1:]
    if not os.path.isabs(prog) or not os.path.isabs(config):
        raise SystemExit("use absolute paths for the executable and configuration")
    # PR_SET_CHILD_SUBREAPER survives exec. Supervisor's SIGCHLD loop will
    # collect orphaned descendants even in containers without a reaping init.
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0) != 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))
    os.execv(prog, [prog, "-n", "-c", config])


if __name__ == "__main__":
    main()
