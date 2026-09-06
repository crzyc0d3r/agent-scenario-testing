"""Offline unit tests: exercise the adapter and transcript formatting without an LLM."""
import asyncio

import scenario
from scenario.types import AgentRole

from travel_agent import TravelAgentAdapter
from travel_agent.crew import TravelPlanner


def test_transcript_formatting():
    msgs = [
        {"role": "user", "content": "I want a beach trip."},
        {"role": "assistant", "content": "Where are you travelling from?"},
    ]
    text = TravelPlanner.format_transcript(msgs)
    assert text == "Traveller: I want a beach trip.\nPlanner: Where are you travelling from?"


def test_adapter_routes_conversation_to_reply_fn():
    seen = {}

    def fake_reply(messages):
        seen["messages"] = messages
        return "Where are you travelling from?"

    adapter = TravelAgentAdapter(reply_fn=fake_reply)
    agent_input = scenario.AgentInput(
        thread_id="t1",
        messages=[{"role": "user", "content": "Plan me a weekend away"}],
        new_messages=[{"role": "user", "content": "Plan me a weekend away"}],
        judgment_request=None,
        scenario_state=None,  # type: ignore[arg-type]
    )
    out = asyncio.run(adapter.call(agent_input))
    assert out == "Where are you travelling from?"
    assert seen["messages"][0]["content"] == "Plan me a weekend away"
    assert adapter.role == AgentRole.AGENT
