"""Audio modality prototype: full-duplex speech-to-speech sessions with per-person adapters.

Built on the platform's shared contracts (circles.contracts). Until the private platform repo
exists, a vendored copy of the contracts draft is put on the path from ../_vendor.
"""

import os as _os
import sys as _sys

try:  # the real platform package, once installed
    import circles.contracts  # noqa: F401
except ImportError:
    _sys.path.insert(0, _os.path.join(_os.path.dirname(__file__), "..", "_vendor"))
    for _m in [m for m in _sys.modules if m == "circles" or m.startswith("circles.")]:
        del _sys.modules[_m]
    import circles.contracts  # noqa: F401,E402

from .audio import SAMPLE_RATE, FRAME_SAMPLES  # noqa: E402

__all__ = ["SAMPLE_RATE", "FRAME_SAMPLES"]
