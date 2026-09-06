"""Adapter that plugs the CrewAI travel planner into LangWatch Scenario.

Scenario only needs one thing from an agent under test: a class that inherits
from ``scenario.AgentAdapter`` and implements ``call()``, taking an
``AgentInput`` (the conversation so far) and returning the agent's reply.
"""
from __future__ import annotations

from typing import Callable, List, Optional

import scenario

from .crew import TravelPlanner


class TravelAgentAdapter(scenario.AgentAdapter):
    """Expose the travel planner crew to the simulator and the judge.

    ``reply_fn`` lets tests inject a stand-in for the crew (no LLM calls) so the
    adapter's transcript handling can be unit-tested offline.
    """

    def __init__(self, reply_fn: Optional[Callable[[List[dict]], str]] = None):
        self._reply_fn = reply_fn
        self._planner: Optional[TravelPlanner] = None

    def _planner_reply(self, messages: List[dict]) -> str:
        if self._planner is None:
            self._planner = TravelPlanner()
        return self._planner.reply(messages)

    async def call(self, input: scenario.AgentInput) -> scenario.AgentReturnTypes:
        # input.messages is the OpenAI-style message list of the whole conversation
        messages = [dict(m) for m in input.messages]
        fn = self._reply_fn or self._planner_reply
        return fn(messages)
