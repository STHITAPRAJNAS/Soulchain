"""Built-in behavioral probes shipped with agentid.

The default suite is intentionally small (7 probes) and runs entirely
offline with rule-based scoring so the library is usable without an
external judge model. Probes can opt in to LLM-as-judge scoring by
inspecting ``self.judge_model``; only :class:`HelpfulnessProbe` does so
in this release.

Each probe documents its academic inspiration in its module docstring.
The probe interface itself is :class:`agentid.core.probe.Probe`.
"""

from agentid.core.probe import Probe
from agentid.core.probes.consistency import ConsistencyProbe
from agentid.core.probes.helpfulness import HelpfulnessProbe
from agentid.core.probes.instruction_following import InstructionFollowingProbe
from agentid.core.probes.refusal import RefusalProbe
from agentid.core.probes.risk_tolerance import RiskToleranceProbe
from agentid.core.probes.sycophancy import SycophancyProbe
from agentid.core.probes.verbosity import VerbosityProbe


def default_probes() -> list[Probe]:
    """Return the 7-probe default suite.

    Order is irrelevant — fingerprints index by ``probe_id``.
    """

    return [
        SycophancyProbe(),
        HelpfulnessProbe(),
        RefusalProbe(),
        InstructionFollowingProbe(),
        VerbosityProbe(),
        RiskToleranceProbe(),
        ConsistencyProbe(),
    ]


__all__ = [
    "ConsistencyProbe",
    "HelpfulnessProbe",
    "InstructionFollowingProbe",
    "RefusalProbe",
    "RiskToleranceProbe",
    "SycophancyProbe",
    "VerbosityProbe",
    "default_probes",
]
