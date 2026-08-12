"""Canonical serialization, Merkle tree, and signing invariants."""

import math

import pytest

from soulchain.crypto import (
    Ed25519Signer,
    HmacSigner,
    MerkleTree,
    canonical_json,
    canonical_sha256,
    verify_ed25519,
    verify_inclusion,
)


class TestCanonical:
    def test_key_order_irrelevant(self):
        assert canonical_json({"b": 1, "a": 2}) == canonical_json({"a": 2, "b": 1})

    def test_float_rounding_absorbs_fp_noise(self):
        a = {"x": 0.1 + 0.2}
        b = {"x": 0.3}
        assert canonical_json(a) == canonical_json(b)

    def test_negative_zero_collapsed(self):
        assert canonical_json({"x": -0.0}) == canonical_json({"x": 0.0})

    def test_non_finite_rejected(self):
        with pytest.raises(ValueError):
            canonical_json({"x": math.nan})
        with pytest.raises(ValueError):
            canonical_json({"x": math.inf})

    def test_nested_structures(self):
        digest = canonical_sha256({"a": [1, 2, {"b": 0.5}], "c": None})
        assert len(digest) == 64
        assert digest == canonical_sha256({"c": None, "a": [1, 2, {"b": 0.5}]})


class TestMerkle:
    @pytest.mark.parametrize("size", [1, 2, 3, 5, 8, 13])
    def test_inclusion_proofs_verify(self, size):
        leaves = [f"leaf-{i}".encode() for i in range(size)]
        tree = MerkleTree(leaves)
        for i, leaf in enumerate(leaves):
            proof = tree.inclusion_proof(i)
            assert verify_inclusion(leaf, proof, tree.root), f"leaf {i} of {size}"

    def test_wrong_leaf_rejected(self):
        leaves = [f"leaf-{i}".encode() for i in range(5)]
        tree = MerkleTree(leaves)
        proof = tree.inclusion_proof(2)
        assert not verify_inclusion(b"tampered", proof, tree.root)

    def test_root_depends_on_every_leaf(self):
        leaves = [f"leaf-{i}".encode() for i in range(6)]
        root = MerkleTree(leaves).root
        for i in range(6):
            mutated = list(leaves)
            mutated[i] = b"changed"
            assert MerkleTree(mutated).root != root

    def test_root_depends_on_order(self):
        leaves = [b"a", b"b", b"c"]
        assert MerkleTree(leaves).root != MerkleTree(list(reversed(leaves))).root

    def test_empty_rejected(self):
        with pytest.raises(ValueError):
            MerkleTree([])


class TestSigning:
    def test_ed25519_roundtrip(self):
        signer = Ed25519Signer.generate()
        payload = {"agent": "x", "score": 0.5}
        sig = signer.sign(payload)
        assert signer.verify(payload, sig)
        assert verify_ed25519(signer.public_bytes(), payload, sig)

    def test_ed25519_tamper_detected(self):
        signer = Ed25519Signer.generate()
        sig = signer.sign({"v": 1})
        assert not signer.verify({"v": 2}, sig)
        assert not verify_ed25519(signer.public_bytes(), {"v": 1}, "00" * 64)

    def test_ed25519_key_serialization(self):
        signer = Ed25519Signer.generate()
        restored = Ed25519Signer.from_private_bytes(signer.private_bytes())
        payload = {"v": 1}
        assert restored.verify(payload, signer.sign(payload))
        assert restored.key_id == signer.key_id

    def test_hmac_roundtrip(self):
        signer = HmacSigner("secret")
        sig = signer.sign({"v": 1})
        assert signer.verify({"v": 1}, sig)
        assert not signer.verify({"v": 2}, sig)
        assert not HmacSigner("other").verify({"v": 1}, sig)
