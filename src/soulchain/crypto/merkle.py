"""RFC 6962-style Merkle tree over interaction digests.

The tree commits a baseline certificate (and each attestation epoch) to
the exact set of observations it was computed from, without storing the
observations. Leaf/node hashes use the RFC 6962 domain-separation
prefixes (0x00 for leaves, 0x01 for interior nodes) so a leaf can never
be confused with an interior node — the same construction Certificate
Transparency logs use.

Inclusion proofs let a party who holds one raw interaction record prove
it was part of a committed observation set; the verifier needs only the
Merkle root from the signed certificate or attestation.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

_LEAF_PREFIX = b"\x00"
_NODE_PREFIX = b"\x01"


def _leaf_hash(data: bytes) -> bytes:
    return hashlib.sha256(_LEAF_PREFIX + data).digest()


def _node_hash(left: bytes, right: bytes) -> bytes:
    return hashlib.sha256(_NODE_PREFIX + left + right).digest()


@dataclass(frozen=True)
class InclusionProof:
    """Audit path for one leaf: sibling hashes from leaf level to root."""

    leaf_index: int
    tree_size: int
    path: tuple[str, ...]  # hex-encoded sibling hashes, leaf level first


class MerkleTree:
    """Merkle tree over an ordered list of leaf payloads (bytes)."""

    def __init__(self, leaves: list[bytes]):
        if not leaves:
            raise ValueError("MerkleTree requires at least one leaf")
        self._leaf_hashes = [_leaf_hash(leaf) for leaf in leaves]
        self._levels: list[list[bytes]] = [self._leaf_hashes]
        level = self._leaf_hashes
        while len(level) > 1:
            nxt: list[bytes] = []
            for i in range(0, len(level), 2):
                if i + 1 < len(level):
                    nxt.append(_node_hash(level[i], level[i + 1]))
                else:
                    # Odd node is promoted unchanged (Bitcoin-style duplication
                    # would allow leaf-set malleability; promotion does not).
                    nxt.append(level[i])
            self._levels.append(nxt)
            level = nxt

    @property
    def root(self) -> str:
        return self._levels[-1][0].hex()

    @property
    def size(self) -> int:
        return len(self._leaf_hashes)

    def inclusion_proof(self, index: int) -> InclusionProof:
        if not 0 <= index < self.size:
            raise IndexError(f"leaf index {index} out of range for tree of size {self.size}")
        path: list[str] = []
        idx = index
        for level in self._levels[:-1]:
            sibling = idx ^ 1
            if sibling < len(level):
                path.append(level[sibling].hex())
            idx //= 2
        return InclusionProof(leaf_index=index, tree_size=self.size, path=tuple(path))


def verify_inclusion(leaf: bytes, proof: InclusionProof, root: str) -> bool:
    """Verify that ``leaf`` is committed under ``root`` via ``proof``."""

    node = _leaf_hash(leaf)
    idx = proof.leaf_index
    # Reconstruct level widths to know when an odd node was promoted.
    width = proof.tree_size
    path = iter(proof.path)
    while width > 1:
        sibling_idx = idx ^ 1
        if sibling_idx < width:
            try:
                sibling = bytes.fromhex(next(path))
            except StopIteration:
                return False
            node = _node_hash(node, sibling) if idx % 2 == 0 else _node_hash(sibling, node)
        # else: promoted odd node, hash unchanged
        idx //= 2
        width = (width + 1) // 2
    if next(path, None) is not None:
        return False
    return node.hex() == root


def merkle_root(leaves: list[bytes]) -> str:
    """Convenience: root of a tree over ``leaves``."""

    return MerkleTree(leaves).root


__all__ = ["MerkleTree", "InclusionProof", "verify_inclusion", "merkle_root"]
