"""Loads the C++ code.

The threads of OpenMP normally keep a processor busy while they wait for each other. When several
programs share the machine, that makes all of them many times slower. The setting that lets waiting
threads sleep is read once, when the C++ code is loaded, so it is set here for that moment only. A
choice made by the user in the environment is respected.
"""

import os

_NAMES = ("OMP_WAIT_POLICY", "GOMP_SPINCOUNT", "KMP_BLOCKTIME")
_ours = not any(name in os.environ for name in _NAMES)
if _ours:
    os.environ["OMP_WAIT_POLICY"] = "passive"
try:
    from . import _core as core

    core.max_threads()  # the OpenMP library of LLVM, used on a Mac, reads its settings at the first call
finally:
    if _ours:
        del os.environ["OMP_WAIT_POLICY"]

__all__ = ["core"]
