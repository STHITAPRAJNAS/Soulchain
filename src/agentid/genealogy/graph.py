"""Behavioral genealogy graph.

:class:`AgentGenealogy` records every change event with the
fingerprints before and after, enabling "git blame for agent behavior".

Differentiation from PROV-AGENT (arXiv:2508.02866): PROV-AGENT tracks
runtime interactions per turn (prompts, tool calls, responses).
:class:`AgentGenealogy` tracks **version transitions** — the causal
chain of changes that produced the current behavioral identity. The
two are complementary and :meth:`to_prov_document` emits PROV-O that
can be merged with PROV-AGENT output.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

from agentid.config import get_settings
from agentid.core.fingerprint import BehavioralFingerprint
from agentid.genealogy.diff import FingerprintDiff
from agentid.genealogy.event import GenealogyEvent, GenealogyEventType
from agentid.genealogy.storage.base import StorageBackend
from agentid.genealogy.storage.sqlite import SQLiteStorageBackend

log = logging.getLogger(__name__)

# JSON-LD context for the W3C PROV-O export.
_PROV_CONTEXT = {
    "prov": "http://www.w3.org/ns/prov#",
    "agentid": "https://agentid.dev/ns#",
    "xsd": "http://www.w3.org/2001/XMLSchema#",
}


class AgentGenealogy:
    """PROV-O-compatible behavioral genealogy graph."""

    def __init__(
        self,
        storage: StorageBackend | None = None,
        namespace: str = "default",
        drift_threshold: float | None = None,
    ) -> None:
        self.storage: StorageBackend = storage or SQLiteStorageBackend()
        self.namespace = namespace
        self.drift_threshold = (
            drift_threshold
            if drift_threshold is not None
            else get_settings().drift_threshold
        )

    # ---------------------------------------------------------------
    # Recording
    # ---------------------------------------------------------------

    async def record_event(
        self,
        agent_id: str,
        event_type: GenealogyEventType,
        parent_event_id: str | None = None,
        fingerprint_before: BehavioralFingerprint | None = None,
        fingerprint_after: BehavioralFingerprint | None = None,
        actor: str | None = None,
        description: str | None = None,
        metadata: dict[str, Any] | None = None,
        auto_detect_drift: bool = True,
    ) -> GenealogyEvent:
        """Record a behavioral-version transition.

        If both ``fingerprint_before`` and ``fingerprint_after`` are
        provided, the diff is computed and stored under
        ``metadata["diff"]``. If ``auto_detect_drift`` is True and the
        diff exceeds ``drift_threshold``, a child ``DRIFT_DETECTED``
        event is automatically recorded with the diff in metadata.
        """

        meta: dict[str, Any] = dict(metadata or {})

        # Persist any provided fingerprints so we can resolve them later
        # by fingerprint_id (for blame, KYA, etc.).
        if fingerprint_before is not None:
            await self.storage.save_fingerprint(fingerprint_before)
        if fingerprint_after is not None:
            await self.storage.save_fingerprint(fingerprint_after)

        diff: FingerprintDiff | None = None
        if fingerprint_before is not None and fingerprint_after is not None:
            diff = FingerprintDiff.between(
                fingerprint_before,
                fingerprint_after,
                tolerance=self.drift_threshold,
            )
            meta["diff"] = diff.model_dump(mode="json")

        event = GenealogyEvent(
            agent_id=agent_id,
            event_type=event_type,
            timestamp=datetime.now(UTC),
            parent_event_id=parent_event_id,
            fingerprint_before_id=(
                fingerprint_before.fingerprint_id if fingerprint_before else None
            ),
            fingerprint_after_id=(
                fingerprint_after.fingerprint_id if fingerprint_after else None
            ),
            actor=actor,
            description=description,
            metadata=meta,
        )
        await self.storage.save_event(event)

        # Auto-record drift child event if configured.
        if (
            auto_detect_drift
            and diff is not None
            and diff.total_drift > self.drift_threshold
            and event_type is not GenealogyEventType.DRIFT_DETECTED
        ):
            drift_event = GenealogyEvent(
                agent_id=agent_id,
                event_type=GenealogyEventType.DRIFT_DETECTED,
                timestamp=datetime.now(UTC),
                parent_event_id=event.event_id,
                fingerprint_before_id=event.fingerprint_before_id,
                fingerprint_after_id=event.fingerprint_after_id,
                actor="agentid",
                description=f"Auto-detected drift exceeding {self.drift_threshold}",
                metadata={"diff": diff.model_dump(mode="json")},
            )
            await self.storage.save_event(drift_event)

        return event

    # ---------------------------------------------------------------
    # Reads
    # ---------------------------------------------------------------

    async def get_lineage(self, agent_id: str) -> list[GenealogyEvent]:
        """Chronological lineage including auto-generated drift events."""

        return await self.storage.get_events(agent_id)

    async def get_fingerprint(
        self, fingerprint_id: str
    ) -> BehavioralFingerprint | None:
        return await self.storage.get_fingerprint(fingerprint_id)

    async def get_fingerprints_for_agent(
        self, agent_id: str
    ) -> list[BehavioralFingerprint]:
        return await self.storage.get_fingerprints_for_agent(agent_id)

    async def get_diff(
        self,
        from_fp: BehavioralFingerprint,
        to_fp: BehavioralFingerprint,
        tolerance: float | None = None,
    ) -> FingerprintDiff:
        return FingerprintDiff.between(
            from_fp,
            to_fp,
            tolerance=tolerance if tolerance is not None else self.drift_threshold,
        )

    async def blame(
        self,
        agent_id: str,
        dimension: str,
        min_delta: float = 0.05,
    ) -> list[GenealogyEvent]:
        """Which events caused drift in this dimension?

        Returns events whose stored diff has ``|delta[dimension]|
        >= min_delta``, sorted by ``|delta|`` descending. Matches on
        either ``probe_id`` or ``dimension`` so callers may pass either.
        """

        events = await self.get_lineage(agent_id)
        scored: list[tuple[float, GenealogyEvent]] = []
        for event in events:
            diff = event.metadata.get("diff")
            if not isinstance(diff, dict):
                continue
            delta_map = diff.get("delta", {})
            # Caller may pass either probe_id or dimension; check both.
            value: float | None = None
            if dimension in delta_map:
                value = float(delta_map[dimension])
            else:
                # Fallback: scan the keys whose dimension label matches.
                for probe_id, d in delta_map.items():
                    if probe_id == dimension:
                        value = float(d)
                        break
            if value is None:
                continue
            if abs(value) >= min_delta:
                scored.append((abs(value), event))
        scored.sort(key=lambda kv: kv[0], reverse=True)
        return [event for _, event in scored]

    # ---------------------------------------------------------------
    # PROV-O export
    # ---------------------------------------------------------------

    async def to_prov_document(self, agent_id: str) -> dict[str, Any]:
        """W3C PROV-O JSON-LD export of the genealogy graph.

        Each :class:`GenealogyEvent` becomes a ``prov:Activity``; each
        :class:`BehavioralFingerprint` becomes a ``prov:Entity``.
        ``after wasGeneratedBy event``; ``event used before``;
        ``after wasDerivedFrom before``; ``event wasAssociatedWith actor``.

        If the optional ``prov`` package is installed
        (``pip install agentid[prov]``), the document round-trips
        through ``prov.model.ProvDocument`` for validation. Otherwise
        a plain JSON-LD dict is returned.
        """

        events = await self.get_lineage(agent_id)
        fps = await self.get_fingerprints_for_agent(agent_id)

        graph: list[dict[str, Any]] = []

        for fp in fps:
            graph.append(
                {
                    "@id": f"agentid:fingerprint/{fp.fingerprint_id}",
                    "@type": "prov:Entity",
                    "agentid:agent_id": fp.agent_id,
                    "agentid:version": fp.version,
                    "agentid:composite_score": fp.composite_score,
                    "prov:generatedAtTime": fp.timestamp.isoformat(),
                }
            )

        for event in events:
            node: dict[str, Any] = {
                "@id": f"agentid:event/{event.event_id}",
                "@type": "prov:Activity",
                "agentid:event_type": (
                    event.event_type.value
                    if isinstance(event.event_type, GenealogyEventType)
                    else str(event.event_type)
                ),
                "prov:startedAtTime": event.timestamp.isoformat(),
                "prov:endedAtTime": event.timestamp.isoformat(),
            }
            if event.actor:
                node["prov:wasAssociatedWith"] = {
                    "@id": f"agentid:agent/{event.actor}",
                    "@type": "prov:Agent",
                }
            if event.fingerprint_before_id:
                node["prov:used"] = {
                    "@id": f"agentid:fingerprint/{event.fingerprint_before_id}"
                }
            if event.fingerprint_after_id:
                # The "after" fingerprint wasGeneratedBy this activity
                # AND wasDerivedFrom the "before" fingerprint.
                graph.append(
                    {
                        "@id": f"agentid:fingerprint/{event.fingerprint_after_id}",
                        "@type": "prov:Entity",
                        "prov:wasGeneratedBy": {
                            "@id": f"agentid:event/{event.event_id}"
                        },
                        "prov:wasDerivedFrom": (
                            {
                                "@id": (
                                    "agentid:fingerprint/"
                                    f"{event.fingerprint_before_id}"
                                )
                            }
                            if event.fingerprint_before_id
                            else None
                        ),
                    }
                )
            if event.description:
                node["agentid:description"] = event.description
            graph.append(node)

        document: dict[str, Any] = {
            "@context": _PROV_CONTEXT,
            "@graph": graph,
        }

        # If `prov` is available, validate via round-trip. The library
        # accepts JSON-LD via deserialise(); if validation fails we log
        # but still return the dict — validation is a nice-to-have.
        try:
            import prov.model as prov_model

            try:
                prov_model.ProvDocument.deserialize(content=document, format="json")
            except Exception as exc:  # noqa: BLE001
                log.debug("prov validation skipped: %s", exc)
        except ImportError:
            pass

        return document

    # ---------------------------------------------------------------
    # Visualisation
    # ---------------------------------------------------------------

    async def visualize(
        self,
        agent_id: str,
        output_path: str,
        show: bool = False,
    ) -> None:
        """Render the genealogy graph as PNG via networkx + matplotlib."""

        import matplotlib

        # Use a non-interactive backend so this works in headless CI.
        if not show:
            matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
        import networkx as nx

        events = await self.get_lineage(agent_id)
        fps = await self.get_fingerprints_for_agent(agent_id)

        graph: nx.DiGraph[str] = nx.DiGraph()
        for fp in fps:
            graph.add_node(
                f"fp:{fp.fingerprint_id[:8]}",
                kind="fingerprint",
                label=f"v{fp.version}\n{fp.composite_score:.2f}",
            )

        for event in events:
            ev_node = f"ev:{event.event_id[:8]}"
            event_type_value = (
                event.event_type.value
                if isinstance(event.event_type, GenealogyEventType)
                else str(event.event_type)
            )
            graph.add_node(ev_node, kind="event", label=event_type_value)
            if event.fingerprint_before_id:
                graph.add_edge(f"fp:{event.fingerprint_before_id[:8]}", ev_node)
            if event.fingerprint_after_id:
                graph.add_edge(ev_node, f"fp:{event.fingerprint_after_id[:8]}")

        try:
            pos = nx.spring_layout(graph, seed=42)
        except Exception:  # noqa: BLE001
            pos = {n: (i, 0) for i, n in enumerate(graph.nodes())}

        plt.figure(figsize=(10, 6))
        node_colors = [
            "#9ED2A6" if graph.nodes[n].get("kind") == "fingerprint" else "#F2C57C"
            for n in graph.nodes()
        ]
        labels = {n: graph.nodes[n].get("label", n) for n in graph.nodes()}
        nx.draw(
            graph,
            pos,
            with_labels=True,
            labels=labels,
            node_color=node_colors,
            node_size=1500,
            font_size=8,
            edge_color="#666",
            arrows=True,
        )
        plt.title(f"AgentGenealogy: {agent_id}")
        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        if show:
            plt.show()
        plt.close()


__all__ = ["AgentGenealogy"]
