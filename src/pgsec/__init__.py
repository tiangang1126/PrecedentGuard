"""PrecedentGuard v2 - AAAI 2027 Oral-ready research codebase.

Paper: PrecedentGuard - Auditable Causal-Trajectory Memory for
       Lightweight Agent Safety Governance (AAAI 2027).

Top-level public API mirrors the paper structure (§ numbers in module docstrings).
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("pgsec")
except PackageNotFoundError:  # editable install
    __version__ = "2.0.0-dev"

__all__ = ["__version__"]
