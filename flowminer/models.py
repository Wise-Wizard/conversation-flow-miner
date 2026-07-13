"""Domain models. Everything the UI sees is defined here.

Design invariant: every `*_verbatim`, `question`, and `answer` string is a
*literal substring* of a real turn from a real uploaded conversation. Nothing is
paraphrased or invented — see `flowminer.metrics.check_grounding`.
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

Speaker = Literal["agent", "customer"]


class Turn(BaseModel):
    """One utterance in a conversation."""
    speaker: Speaker
    text: str
    idx: int  # 0-based position within its conversation


class Conversation(BaseModel):
    id: str
    source_file: str
    turns: list[Turn]

    def text_of(self, idx: int) -> str:
        return self.turns[idx].text


class Provenance(BaseModel):
    """Points a displayed quote back to the exact source turn."""
    conversation_id: str
    turn_idx: int


class FlowStep(BaseModel):
    """A single step in the mined main flow."""
    order: int
    name: str                       # short intent label (LLM- or keyword-derived)
    initiator: Speaker              # who typically drives this step
    agent_verbatim: str             # representative real quote from the agent
    customer_verbatim: str          # representative real quote from the customer
    agent_provenance: Optional[Provenance] = None
    customer_provenance: Optional[Provenance] = None
    coverage: float                 # fraction of conversations containing this step (0..1)
    occurrences: int                # number of conversations containing this step


class EdgeCase(BaseModel):
    """An off-main-flow question/answer combination."""
    id: str
    name: str                       # short label of the edge situation
    question: str                   # representative customer utterance (real quote)
    answer: str                     # representative agent response (real quote)
    question_provenance: Optional[Provenance] = None
    answer_provenance: Optional[Provenance] = None
    frequency: int                  # number of conversations where it occurs
    source_conversations: list[str] = Field(default_factory=list)


class Metrics(BaseModel):
    main_flow_coverage: float       # scenario-level: share of calls fully explained by main flow
    main_flow_turn_coverage: float  # turn-level: share of on-path turns mapped to a main step
    edge_coverage: float            # share of off-path occurrences represented by a listed edge
    redundancy_score: float         # max pairwise similarity among listed items (lower better)
    grounding_ok: bool              # every verbatim is a real substring of a source turn
    grounding_offenders: list[str] = Field(default_factory=list)
    conversation_count: int = 0
    turn_count: int = 0
    used_gemini: bool = False       # True if real LLM labels used, False if offline fallback

    # targets from the brief, echoed so the UI can render pass/fail
    target_main_flow_coverage: float = 0.95
    target_edge_coverage: float = 0.75

    @property
    def meets_targets(self) -> bool:
        return (
            self.main_flow_coverage >= self.target_main_flow_coverage
            and self.edge_coverage >= self.target_edge_coverage
            and self.grounding_ok
        )


class AnalysisResult(BaseModel):
    steps: list[FlowStep]
    edges: list[EdgeCase]
    metrics: Metrics
    domain_hint: str = ""           # e.g. inferred subject of the calls (display only)
    audio_count: int = 0            # source files that were voice recordings (transcribed)
    text_count: int = 0             # source files that were text transcripts
