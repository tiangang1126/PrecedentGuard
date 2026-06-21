"""Ed25519 signing primitives for the signed audit tier (§2.2).

Used to sign L_i fields so attackers cannot forge benign-sensitive
exemption tags through label-flip-style attacks. WORM log holds the
ledger of all signature events.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from nacl.encoding import RawEncoder
from nacl.exceptions import BadSignatureError
from nacl.signing import SigningKey, VerifyKey


class Ed25519Signer:
    """Wrapper around PyNaCl Ed25519 signing key."""

    def __init__(self, key_path: Optional[Path] = None, key_id: str = "default"):
        self.key_id = key_id
        if key_path is not None and Path(key_path).exists():
            with Path(key_path).open("rb") as f:
                seed = f.read()
            self._sk = SigningKey(seed)
        else:
            self._sk = SigningKey.generate()
            if key_path is not None:
                Path(key_path).parent.mkdir(parents=True, exist_ok=True)
                with Path(key_path).open("wb") as f:
                    f.write(self._sk.encode(RawEncoder))

    # ------------------------------------------------------------
    def sign(self, message: bytes) -> str:
        signed = self._sk.sign(message)
        return signed.signature.hex()

    def get_verifier(self) -> "Ed25519Verifier":
        return Ed25519Verifier(self._sk.verify_key, self.key_id)


class Ed25519Verifier:
    def __init__(self, verify_key: VerifyKey, key_id: str = "default"):
        self.key_id = key_id
        self._vk = verify_key

    def verify(self, message: bytes, signature_hex: str) -> bool:
        try:
            self._vk.verify(message, bytes.fromhex(signature_hex))
            return True
        except (BadSignatureError, ValueError):
            return False

    def export_pubkey(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with Path(path).open("wb") as f:
            f.write(self._vk.encode(RawEncoder))


def load_verifier(pubkey_path: Path, key_id: str = "default") -> Ed25519Verifier:
    with Path(pubkey_path).open("rb") as f:
        raw = f.read()
    return Ed25519Verifier(VerifyKey(raw), key_id)
