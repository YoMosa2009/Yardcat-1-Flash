"""Windows compatibility shims for upstream Fireworks cookbook.

1. Provides a minimal POSIX `resource` stub imported by `training.utils.memlog`.
2. Switches asyncio from ProactorEventLoop to WindowsSelectorEventLoopPolicy to
   prevent Python 3.12 IOCP `[WinError 995] / InvalidStateError` crashes when
   Fireworks `ServerlessSampler.replace()` closes active HTTP sockets on weight sync.
"""

from __future__ import annotations

import asyncio
import sys
import types
from types import SimpleNamespace


def install_windows_shims() -> None:
    if sys.platform != "win32":
        return

    if "resource" not in sys.modules:
        mod = types.ModuleType("resource")
        mod.RUSAGE_SELF = 0  # type: ignore[attr-defined]
        mod.RUSAGE_CHILDREN = -1  # type: ignore[attr-defined]

        def _getrusage(_who: int = 0) -> SimpleNamespace:
            return SimpleNamespace(ru_maxrss=0)

        mod.getrusage = _getrusage  # type: ignore[attr-defined]
        sys.modules["resource"] = mod

    try:
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    except Exception:
        pass


install_windows_shims()
