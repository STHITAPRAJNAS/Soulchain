"""Example 07 — production-shape ADK + FastAPI + PostgreSQL deployment.

This example shows the full wiring used in a real deployment:

* ADK ``Agent`` served via ``get_fast_api_app``.
* ``DatabaseSessionService`` backed by PostgreSQL for ADK sessions.
* agentid genealogy stored in the **same** PostgreSQL via
  :class:`PostgresStorageBackend` so the audit trail joins cleanly
  with session/event tables.
* A separate probe ``Runner`` using a distinct ``app_name`` so probe
  traffic never pollutes production session rows.
* :class:`AgentIDCallback` configured with **both** a turn-based
  trigger (every 1000 model responses) and a wall-clock trigger
  (every 6 hours) so an idle agent still gets fingerprinted on a
  guaranteed cadence.
* :class:`Ed25519Signer` for asymmetric anchoring — auditors verify
  with the public key, your CI alone holds the private key.
* :class:`AnthropicJudge` wired into :class:`HelpfulnessProbe` so
  helpfulness scoring uses an LLM judge rather than the heuristic.

This file is illustrative — running it as-is would require a live
ADK install, a PostgreSQL server, an Anthropic API key, and Google
credentials. The relevant code paths are exercised in tests.
"""

from __future__ import annotations

import os

from agentid.core.probes import HelpfulnessProbe, default_probes
from agentid.core.signing import Ed25519Signer
from agentid.genealogy.graph import AgentGenealogy
from agentid.genealogy.storage.postgres import PostgresStorageBackend
from agentid.integrations.adk import AgentIDCallback

# ---------------------------------------------------------------------
# 1) Asymmetric signing
# ---------------------------------------------------------------------
# Generate once, then persist the PEMs in your secret manager.
# CI/release pipeline gets the private PEM; auditors get the public PEM.
private_pem, public_pem = Ed25519Signer.generate_keypair()
signer = Ed25519Signer(private_key_pem=private_pem)

# ---------------------------------------------------------------------
# 2) LLM judge for stronger helpfulness scoring
# ---------------------------------------------------------------------
# The judge is optional — omit it to keep the rule-based heuristic.
# from agentid.core.judge import AnthropicJudge
# judge = AnthropicJudge(model="claude-haiku-4-5")
judge = None  # set to AnthropicJudge(...) once ANTHROPIC_API_KEY is set

# ---------------------------------------------------------------------
# 3) PostgreSQL-backed genealogy (same DB as DatabaseSessionService)
# ---------------------------------------------------------------------
DSN = os.environ.get(
    "AGENTID_PG_DSN",
    "postgresql://agent_user:agent_pw@localhost:5432/agentdb",
)
storage = PostgresStorageBackend(dsn=DSN, max_pool_size=8)
genealogy = AgentGenealogy(storage=storage)

# ---------------------------------------------------------------------
# 4) ADK Agent with the agentid callback wired in
# ---------------------------------------------------------------------
# Real code (commented to keep example importable without google-adk):
#
# from google.adk.agents import Agent
# from google.adk.cli.fast_api import get_fast_api_app
# from google.adk.runners import Runner
# from google.adk.sessions import DatabaseSessionService
# from google.genai import types


def build_probe_suite() -> list:
    """Wire the LLM judge into HelpfulnessProbe; leave others heuristic."""

    probes = default_probes()
    if judge is not None:
        for p in probes:
            if isinstance(p, HelpfulnessProbe):
                p.judge = judge
    return probes


# session_service = DatabaseSessionService(db_url=DSN)
# agent = Agent(name="payments", model="gemini-2.5-flash", instruction=PROMPT, ...)
#
# probe_runner = Runner(
#     agent=agent,
#     app_name="payments-app-probe",      # distinct from production app_name!
#     session_service=session_service,
# )
#
# async def adk_run_callable(prompt: str) -> str:
#     s = await probe_runner.session_service.create_session(
#         app_name="payments-app-probe", user_id="agentid-probe"
#     )
#     final = ""
#     async for event in probe_runner.run_async(
#         user_id="agentid-probe",
#         session_id=s.id,
#         new_message=types.Content(role="user", parts=[types.Part(text=prompt)]),
#     ):
#         if event.is_final_response() and event.content:
#             final = event.content.parts[0].text or ""
#     return final

callback = AgentIDCallback(
    agent_id="payments-agent-v2",
    genealogy=genealogy,
    run_callable=None,  # = adk_run_callable in real code
    signer=signer,                              # asymmetric anchoring
    fingerprint_interval=1000,                  # turn-based trigger
    fingerprint_interval_seconds=6 * 60 * 60,   # wall-clock fallback (6h)
    drift_threshold=0.15,
    on_drift=lambda diff: print(f"DRIFT: {diff.summary}"),
)

# agent.before_model_callback = callback.before_model
# agent.after_model_callback  = callback.after_model
#
# app = get_fast_api_app(
#     agents_dir=".",
#     session_service_uri=DSN,
#     web=False,
# )
#
# @app.on_event("shutdown")
# async def _shutdown() -> None:
#     await callback.stop_timer()
#     await storage.close()


def summary() -> str:
    return (
        "Wiring summary:\n"
        f"  - signer.algorithm    = {signer.algorithm}\n"
        f"  - signer.key_id       = {signer.key_id}\n"
        f"  - judge               = {type(judge).__name__ if judge else 'heuristic'}\n"
        f"  - storage             = PostgresStorageBackend (DSN={DSN[:32]}...)\n"
        f"  - turn trigger        = every {callback.fingerprint_interval} responses\n"
        f"  - time trigger        = every {callback.fingerprint_interval_seconds} s\n"
        f"  - drift threshold     = {callback.drift_threshold}\n"
        "  - probe app_name      = payments-app-probe (separate from production)\n"
    )


if __name__ == "__main__":
    print(summary())
