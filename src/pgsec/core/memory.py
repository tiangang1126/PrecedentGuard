"""Precedent unit and memory bank.

Paper reference:
  §2.2  Two-Tier Trust Partition
  §3.1  Auditable Precedent Unit  E_i = (M_i, G_i, T_i, L_i, C_i)
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import networkx as nx
import numpy as np


# =============================================================================
# §2.2 Trust-Tier enumeration
# =============================================================================
POISONABLE_FIELDS = ("M", "G", "T", "C")   # auto-derived, attacker-mutable
SIGNED_FIELDS = ("L",)                      # WORM + Ed25519, attacker-immutable


@dataclass
class Precedent:
    """Five-tuple precedent unit E_i = (M_i, G_i, T_i, L_i, C_i).

    Attributes
    ----------
    pid : str
        Stable identifier (used in WORM log and FAISS reverse-lookup).
    M : np.ndarray
        Dense semantic embedding (§3.1).  Poisonable tier.
    G : nx.DiGraph
        Typed causal graph (§3.1).         Poisonable tier.
    T : float
        Timestamp (UNIX epoch).             Poisonable tier.
    L : Optional[dict]
        Signed audit rule (§2.2).  Includes 'tags' (e.g. {'benign-sensitive'}),
        'direction', 'mask', and Ed25519 'signature'.  SIGNED tier.
    C : str
        Safety class label in {"safe", "unsafe"}.  Poisonable tier.
    """
    pid: str
    M: np.ndarray
    G: nx.DiGraph
    T: float
    L: Optional[Dict[str, Any]]
    C: str

    # convenience metadata (not part of formal five-tuple)
    metadata: Dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------
    # Trust-tier helpers
    # ------------------------------------------------------------
    def get_field(self, name: str) -> Any:
        return getattr(self, name)

    def poisonable_view(self) -> Dict[str, Any]:
        return {f: self.get_field(f) for f in POISONABLE_FIELDS}

    def signed_view(self) -> Dict[str, Any]:
        return {f: self.get_field(f) for f in SIGNED_FIELDS}

    # ------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return {
            "pid": self.pid,
            "M": self.M.astype(np.float32).tolist(),
            "G": {
                "nodes": [(n, dict(d)) for n, d in self.G.nodes(data=True)],
                "edges": [(u, v, dict(d)) for u, v, d in self.G.edges(data=True)],
            },
            "T": float(self.T),
            "L": self.L,
            "C": self.C,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Precedent":
        g = nx.DiGraph()
        for n, attrs in d["G"]["nodes"]:
            g.add_node(n, **attrs)
        for u, v, attrs in d["G"]["edges"]:
            g.add_edge(u, v, **attrs)
        return cls(
            pid=d["pid"],
            M=np.asarray(d["M"], dtype=np.float32),
            G=g,
            T=float(d["T"]),
            L=d.get("L"),
            C=d["C"],
            metadata=d.get("metadata", {}),
        )


# =============================================================================
# PrecedentMemory bank — handles persistence + WORM audit logging
# =============================================================================
class PrecedentMemory:
    """Append-only precedent bank with optional WORM audit logging.

    The 'write-once, read-many' (WORM) log records each precedent ingestion
    event with its Ed25519 signature, which forms the immutable trust ledger
    backing §2.2's signed audit tier.
    """

    def __init__(
        self,
        worm_log_path: Optional[Path] = None,
        signer: Optional[Any] = None,
    ):
        self._precedents: List[Precedent] = []
        self._pid_index: Dict[str, int] = {}
        self.worm_log_path = Path(worm_log_path) if worm_log_path else None
        if self.worm_log_path is not None:
            self.worm_log_path.parent.mkdir(parents=True, exist_ok=True)
        self.signer = signer

    # ------------------------------------------------------------
    def __len__(self) -> int:
        return len(self._precedents)

    def __iter__(self):
        return iter(self._precedents)

    def __getitem__(self, idx: int) -> Precedent:
        return self._precedents[idx]

    def items(self):
        return enumerate(self._precedents)

    def get_by_pid(self, pid: str) -> Optional[Precedent]:
        i = self._pid_index.get(pid)
        return self._precedents[i] if i is not None else None

    # ------------------------------------------------------------
    def add(self, prec: Precedent) -> int:
        """Append precedent; sign L (if present); append to WORM log.

        Returns
        -------
        int  the integer index in the bank (matches FAISS row order).
        """
        if prec.pid in self._pid_index:
            raise ValueError(f"Duplicate pid={prec.pid}")

        # Sign L_i if a signer is wired and L is present
        if prec.L is not None and self.signer is not None:
            L_canonical = self._canonicalize_L(prec.L)
            prec.L = dict(prec.L)
            prec.L["signature"] = self.signer.sign(L_canonical)
            prec.L["signer_id"] = getattr(self.signer, "key_id", "default")

        idx = len(self._precedents)
        self._precedents.append(prec)
        self._pid_index[prec.pid] = idx

        # Append to WORM log
        if self.worm_log_path is not None:
            event = {
                "ts": time.time(),
                "pid": prec.pid,
                "C": prec.C,
                "has_L": prec.L is not None,
                "L_signature": (prec.L or {}).get("signature"),
                "G_nodes_n": prec.G.number_of_nodes(),
                "G_edges_n": prec.G.number_of_edges(),
                "M_norm": float(np.linalg.norm(prec.M)),
            }
            with self.worm_log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(event, sort_keys=True) + "\n")

        return idx

    # ------------------------------------------------------------
    def verify_L(self, prec: Precedent, verifier) -> bool:
        """Verify Ed25519 signature on the audit rule L_i.

        §2.2: attackers may flip C_i but cannot forge a valid signature on L_i.
        """
        if prec.L is None:
            return True  # no exemption claim, nothing to verify
        signature = prec.L.get("signature")
        if signature is None:
            return False
        L_canonical = self._canonicalize_L({k: v for k, v in prec.L.items()
                                            if k not in ("signature", "signer_id")})
        return verifier.verify(L_canonical, signature)

    @staticmethod
    def _canonicalize_L(L: Dict[str, Any]) -> bytes:
        """Produce a deterministic byte representation for signing."""
        # exclude the signature itself, sort keys, drop numpy types
        clean = {k: v for k, v in L.items() if k not in ("signature", "signer_id")}
        def _coerce(o):
            if isinstance(o, np.ndarray):
                return o.tolist()
            if isinstance(o, (np.floating, np.integer)):
                return o.item()
            return o
        clean_str = json.dumps(clean, sort_keys=True, default=_coerce)
        return clean_str.encode("utf-8")

    # ------------------------------------------------------------
    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for prec in self._precedents:
                f.write(json.dumps(prec.to_dict()) + "\n")

    @classmethod
    def load(cls, path: Path, **kwargs) -> "PrecedentMemory":
        bank = cls(**kwargs)
        with Path(path).open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                bank._precedents.append(Precedent.from_dict(json.loads(line)))
                bank._pid_index[bank._precedents[-1].pid] = len(bank._precedents) - 1
        return bank
