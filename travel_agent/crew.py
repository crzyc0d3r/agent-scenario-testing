"""A small CrewAI crew that plans a trip from a free-form user request.

The crew is deliberately tiny (one agent, one task) so the interesting part of
this repository, testing the agent with *other* agents, stays in focus.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List, Optional

from crewai import Agent, Crew, Process, Task


def _model_name() -> str:
    return os.getenv("TRAVEL_AGENT_MODEL", "gpt-4o-mini")


def build_travel_crew(model: Optional[str] = None) -> Crew:
    """Build the planner crew.

    The planner receives the full conversation so far (as a transcript) and is
    asked to reply with suggestions, a brief itinerary and an estimated budget.
    It is explicitly told to ask for missing information such as the traveller's
    starting location, which is exactly the behaviour the judge checks for.
    """
    planner = Agent(
        role="Travel Planner",
        goal=(
            "Turn a traveller's request into concrete, realistic travel "
            "suggestions with a short itinerary and an estimated budget."
        ),
        backstory=(
            "You are a seasoned travel consultant. You give practical, specific "
            "recommendations and you never guess: if you need the traveller's "
            "starting city, dates, budget or group size to give good advice, "
            "you ask for them before planning."
        ),
        llm=model or _model_name(),
        verbose=False,
        allow_delegation=False,
    )

    plan = Task(
        description=(
            "Below is the conversation so far between a traveller and you, the "
            "travel planner. Write your next reply.\n\n"
            "Conversation:\n{conversation}\n\n"
            "Rules:\n"
            "- If the traveller has not told you where they are travelling FROM, "
            "ask for their starting location before proposing destinations.\n"
            "- Once you know enough, reply with: (1) 2-3 destination suggestions, "
            "(2) a brief day-by-day itinerary for the best option, and "
            "(3) an estimated total budget in USD with a one-line breakdown.\n"
            "- Keep the reply under 250 words and conversational."
        ),
        expected_output="A single conversational reply to the traveller.",
        agent=planner,
    )

    return Crew(agents=[planner], tasks=[plan], process=Process.sequential, verbose=False)


@dataclass
class TravelPlanner:
    """Thin wrapper that runs the crew on a conversation transcript."""

    model: Optional[str] = None
    _crew: Crew = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._crew = build_travel_crew(self.model)

    @staticmethod
    def format_transcript(messages: List[dict]) -> str:
        lines = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content") or ""
            if not isinstance(content, str):
                content = str(content)
            speaker = "Traveller" if role == "user" else "Planner"
            lines.append(f"{speaker}: {content}")
        return "\n".join(lines) if lines else "Traveller: (no message yet)"

    def reply(self, messages: List[dict]) -> str:
        transcript = self.format_transcript(messages)
        result = self._crew.kickoff(inputs={"conversation": transcript})
        return str(getattr(result, "raw", result)).strip()
