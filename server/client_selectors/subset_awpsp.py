"""Deprecated compatibility wrapper for ROSS.

Use :mod:`client_selectors.ross` and ``ROSSSelector``/``ROSSBaseSelector`` in
new code. This module remains so old imports do not break.
"""

from .ross import (  # noqa: F401
    ClientMetadata,
    ROSSBaseSelector,
    ROSSConfig,
    ROSSSelector,
    SubsetAwareAWPSP,
    SubsetAwareConfig,
    average_pairwise_distance,
    cosine_distance,
)
