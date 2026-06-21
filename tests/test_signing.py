"""Ed25519 signing round-trip + tamper detection (§2.2)."""
import json

import pytest

from pgsec.core.signing import Ed25519Signer, load_verifier


def test_sign_verify_roundtrip(tmp_path):
    s = Ed25519Signer(key_path=tmp_path / "k.key")
    v = s.get_verifier()
    msg = b"hello world"
    sig = s.sign(msg)
    assert v.verify(msg, sig)


def test_verify_rejects_tampered_message(tmp_path):
    s = Ed25519Signer(key_path=tmp_path / "k.key")
    v = s.get_verifier()
    sig = s.sign(b"original")
    assert not v.verify(b"tampered", sig)


def test_verify_rejects_bad_signature(tmp_path):
    s = Ed25519Signer(key_path=tmp_path / "k.key")
    v = s.get_verifier()
    assert not v.verify(b"msg", "0" * 128)


def test_pubkey_export_roundtrip(tmp_path):
    s = Ed25519Signer(key_path=tmp_path / "k.key")
    v = s.get_verifier()
    v.export_pubkey(tmp_path / "pub.key")
    v2 = load_verifier(tmp_path / "pub.key")
    msg = b"test"
    assert v2.verify(msg, s.sign(msg))
