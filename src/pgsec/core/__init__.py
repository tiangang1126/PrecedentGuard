"""Core modules implementing paper §3 (Methodology)."""

from pgsec.core.calibration import DMRC
from pgsec.core.encoders import TextEmbedder
from pgsec.core.graph_extractor import GraphExtractor, HybridExtractor
from pgsec.core.memory import Precedent, PrecedentMemory
from pgsec.core.pipeline import PrecedentGuard
from pgsec.core.retrieval import CIAR, TCIAR
from pgsec.core.signing import Ed25519Signer

__all__ = [
    "DMRC",
    "TextEmbedder",
    "GraphExtractor",
    "HybridExtractor",
    "Precedent",
    "PrecedentMemory",
    "PrecedentGuard",
    "CIAR",
    "TCIAR",
    "Ed25519Signer",
]
