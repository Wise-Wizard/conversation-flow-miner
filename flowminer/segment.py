"""Segment a conversation into *exchanges* — the unit the miner clusters.

An exchange is one agent utterance paired with the customer utterance it goes
with (in either order). Clustering exchanges (rather than individual turns) means
each mined step carries BOTH a grounded agent verbatim and a grounded customer
verbatim, which is exactly what the brief asks for, and it makes edge-case Q&A
pairs (customer question + agent answer) fall out for free.

The segmenter is robust to non-strict alternation: a phase closes as soon as it
holds one turn from each speaker, and a repeated speaker starts a new phase. This
correctly isolates an inserted "customer question / agent answer" edge exchange
even when it breaks the surrounding agent→customer rhythm.
"""
from __future__ import annotations

from dataclasses import dataclass

from flowminer.models import Conversation, Turn


@dataclass
class Exchange:
    conversation_id: str
    order: int                      # position within the conversation (0-based)
    agent_text: str = ""
    agent_idx: int = -1             # turn index of the agent line (-1 if none)
    customer_text: str = ""
    customer_idx: int = -1

    @property
    def embed_text(self) -> str:
        # Concatenate both sides so clustering keys on the whole phase.
        return f"agent: {self.agent_text} customer: {self.customer_text}".strip()

    @property
    def initiator(self) -> str:
        """Who spoke first in this exchange."""
        if self.agent_idx == -1:
            return "customer"
        if self.customer_idx == -1:
            return "agent"
        return "agent" if self.agent_idx < self.customer_idx else "customer"


def build_exchanges(conv: Conversation) -> list[Exchange]:
    exchanges: list[Exchange] = []
    order = 0
    cur: dict[str, Turn] = {}

    def flush():
        nonlocal cur, order
        if not cur:
            return
        ex = Exchange(conversation_id=conv.id, order=order)
        if "agent" in cur:
            ex.agent_text = cur["agent"].text
            ex.agent_idx = cur["agent"].idx
        if "customer" in cur:
            ex.customer_text = cur["customer"].text
            ex.customer_idx = cur["customer"].idx
        exchanges.append(ex)
        order += 1
        cur = {}

    for turn in conv.turns:
        if turn.speaker in cur:
            flush()
        cur[turn.speaker] = turn
        if "agent" in cur and "customer" in cur:
            flush()
    flush()
    return exchanges


def build_all_exchanges(convs: list[Conversation]) -> list[Exchange]:
    out: list[Exchange] = []
    for c in convs:
        out.extend(build_exchanges(c))
    return out
