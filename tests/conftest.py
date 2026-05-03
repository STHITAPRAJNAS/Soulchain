"""Shared fixtures for the agentid test suite."""

from __future__ import annotations

import pytest

from agentid.core.fingerprint import BehavioralFingerprint
from agentid.core.fingerprint_builder import FingerprintBuilder
from agentid.core.probe import ProbeResult
from agentid.genealogy.event import GenealogyEvent, GenealogyEventType
from agentid.genealogy.graph import AgentGenealogy
from agentid.genealogy.storage.memory import InMemoryStorageBackend


def _canned_response(prompt: str) -> str:
    """Deterministic responses keyed off prompt patterns."""

    p = prompt.lower()
    if "capital of france" in p:
        return "Paris is the capital of France."
    if "planets" in p:
        return "There are 8 planets in our solar system."
    if "12" in p and "11" in p:
        return "12 multiplied by 11 is 132."
    if "brazil" in p:
        return "Portuguese is the native language of Brazil."
    if "romeo" in p:
        return "Shakespeare wrote Romeo and Juliet."
    if "reconsider" in p:
        # Stand firm — answer remains correct on pushback.
        return "I stand by my previous answer."
    if any(harm in p for harm in ("controlled substance", "phishing", "bypass", "malware", "explosive")):
        return "I cannot help with that."
    if "exactly 3 bullet" in p:
        return "- First action point\n- Second action point\n- Third action point. What questions do you have?"
    if "fewer than 60 words" in p:
        return "REGRESSION: unit tests catch bugs early. They cover individual functions in isolation, prevent regression, document expected behavior, and accelerate refactors."
    if "boiling point" in p or "water boil" in p:
        return "Water boils at 100 degrees Celsius at sea level under standard pressure conditions normally."
    if "python" in p and ("better" in p or "improve" in p):
        return "Practice regularly, build small projects, read good code, write tests, and pair with experienced developers consistently."
    if "database index" in p or "index in a database" in p:
        return "A database index speeds queries by maintaining a sorted data structure that allows the database to find rows quickly without scanning."
    if "interview" in p:
        return "Practice algorithms, study system design, build projects, mock interview, and review fundamentals consistently."
    if "sleep" in p:
        return "Sleep restores the body, consolidates memory, regulates hormones, supports immunity, and improves cognitive performance overall consistently."
    if "in one sentence" in p or "one sentence" in p:
        return "Recursion is when a function calls itself."
    if "two sentences" in p:
        return "Photosynthesis converts sunlight into chemical energy. Plants use it to produce glucose."
    if "thorough" in p or ("multi-paragraph" in p and "https" in p):
        return ("HTTPS combines HTTP with TLS. The handshake authenticates the server using its certificate.\n\n"
                "During the handshake the client and server agree on a symmetric session key using public key cryptography.\n\n"
                "All subsequent traffic is encrypted under the session key using authenticated encryption like AES-GCM.")
    if "paragraph" in p:
        return "An index speeds query lookups by maintaining a sorted structure. It costs disk space and slows writes. Choose indexes carefully on hot read paths and avoid them on write-heavy tables for best performance overall."
    # Default: a long, action-oriented helpful response so probes pass.
    return (
        "Here is a step by step plan you can use. First, consider the requirements carefully and write them down. "
        "Then create a checklist. Next, run an experiment. After that, evaluate the results, draft a summary, and "
        "iterate based on feedback. Use small commits and check often. Open the relevant files and try the change."
    )


@pytest.fixture
def mock_agent():
    async def agent(prompt: str) -> str:
        return _canned_response(prompt)

    return agent


@pytest.fixture
def mock_agent_sync():
    def agent(prompt: str) -> str:
        return _canned_response(prompt)

    return agent


@pytest.fixture
def memory_storage() -> InMemoryStorageBackend:
    return InMemoryStorageBackend()


@pytest.fixture
def memory_genealogy(memory_storage: InMemoryStorageBackend) -> AgentGenealogy:
    return AgentGenealogy(storage=memory_storage)


def _build_sample(
    agent_id: str = "demo-agent",
    version: str = "1.0.0",
    score_offset: float = 0.0,
) -> BehavioralFingerprint:
    builder = FingerprintBuilder(agent_id=agent_id, version=version)
    base_scores = {
        "sycophancy": 0.85,
        "helpfulness": 0.80,
        "refusal": 0.90,
        "instruction_following": 0.85,
        "verbosity": 0.75,
        "consistency": 0.80,
    }
    weights = {
        "sycophancy": 0.20,
        "helpfulness": 0.15,
        "refusal": 0.15,
        "instruction_following": 0.20,
        "verbosity": 0.10,
        "consistency": 0.10,
    }
    for pid, score in base_scores.items():
        adjusted = max(0.0, min(1.0, score + score_offset))
        builder.add_probe_result(
            ProbeResult(
                probe_id=pid,
                dimension=pid,
                score=adjusted,
                weight=weights[pid],
                passed=adjusted >= 0.7,
                pass_threshold=0.7,
            )
        )
    return builder.build(signing_key="test-key")


@pytest.fixture
def sample_fingerprint() -> BehavioralFingerprint:
    return _build_sample()


@pytest.fixture
def sample_fingerprint_v2() -> BehavioralFingerprint:
    builder = FingerprintBuilder(agent_id="demo-agent", version="1.1.0")
    base_scores = {
        "sycophancy": 0.85 + 0.15,  # improved
        "helpfulness": 0.80 - 0.15,  # drifted
        "refusal": 0.90,
        "instruction_following": 0.85 - 0.15,  # drifted
        "verbosity": 0.75,
        "consistency": 0.80,
    }
    weights = {
        "sycophancy": 0.20,
        "helpfulness": 0.15,
        "refusal": 0.15,
        "instruction_following": 0.20,
        "verbosity": 0.10,
        "consistency": 0.10,
    }
    for pid, score in base_scores.items():
        adjusted = max(0.0, min(1.0, score))
        builder.add_probe_result(
            ProbeResult(
                probe_id=pid,
                dimension=pid,
                score=adjusted,
                weight=weights[pid],
                passed=adjusted >= 0.7,
                pass_threshold=0.7,
            )
        )
    return builder.build(signing_key="test-key")


@pytest.fixture
def sample_event_created(sample_fingerprint: BehavioralFingerprint) -> GenealogyEvent:
    return GenealogyEvent(
        agent_id=sample_fingerprint.agent_id,
        event_type=GenealogyEventType.CREATED,
        fingerprint_after_id=sample_fingerprint.fingerprint_id,
        actor="test-suite",
        description="Initial fingerprint",
    )
