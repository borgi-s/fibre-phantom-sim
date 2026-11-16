"""Real-data plenoptic reconstruction (port of the Aug 2026 cleaned notebook).

Reproduces the published 260703 glass-fibre reconstruction from a YAML recipe. The numerics
are a direct port of Scripts/plenoptic-NewAstra-Al12thr_Aug2026_cleaned.ipynb; the ASTRA
geometry and torch operators are reused from phantom_sim.geometry.

Import order matters on the DTU cluster: scipy must be imported before torch (CXXABI error
otherwise), so it is imported here once, first.
"""
try:  # noqa: SIM105
    import scipy  # noqa: F401
except ImportError:  # pragma: no cover
    pass

__version__ = "0.1.0"
