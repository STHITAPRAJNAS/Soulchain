"""Append-only attestation ledgers.

Two backends behind one interface: an in-memory ledger for tests and
short-lived processes, and a JSONL file ledger whose append-only,
one-record-per-line format makes it trivially exportable, diffable, and
streamable to an external transparency log or WORM store.

The ledger stores records; it does not trust them. Chain verification
lives in :mod:`soulchain.audit.verifier` and always re-derives hashes
from content rather than believing what is written.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Protocol, runtime_checkable

from soulchain.chain.attestation import AttestationRecord


@runtime_checkable
class Ledger(Protocol):
    def append(self, record: AttestationRecord) -> None: ...

    def __iter__(self) -> Iterator[AttestationRecord]: ...

    def __len__(self) -> int: ...

    def last(self) -> AttestationRecord | None: ...


class InMemoryLedger:
    def __init__(self) -> None:
        self._records: list[AttestationRecord] = []

    def append(self, record: AttestationRecord) -> None:
        self._records.append(record)

    def __iter__(self) -> Iterator[AttestationRecord]:
        return iter(self._records)

    def __len__(self) -> int:
        return len(self._records)

    def last(self) -> AttestationRecord | None:
        return self._records[-1] if self._records else None


class JsonlLedger:
    """One canonical-JSON attestation record per line, append-only."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._cache: list[AttestationRecord] | None = None

    def _load(self) -> list[AttestationRecord]:
        if self._cache is None:
            records: list[AttestationRecord] = []
            if self.path.exists():
                with self.path.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        line = line.strip()
                        if line:
                            records.append(AttestationRecord.model_validate(json.loads(line)))
            self._cache = records
        return self._cache

    def append(self, record: AttestationRecord) -> None:
        records = self._load()
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record.model_dump(mode="json"), sort_keys=True) + "\n")
        records.append(record)

    def __iter__(self) -> Iterator[AttestationRecord]:
        return iter(self._load())

    def __len__(self) -> int:
        return len(self._load())

    def last(self) -> AttestationRecord | None:
        records = self._load()
        return records[-1] if records else None


__all__ = ["Ledger", "InMemoryLedger", "JsonlLedger"]
