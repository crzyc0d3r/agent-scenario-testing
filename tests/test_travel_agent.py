"""Simulation tests: a User Simulator talks to the planner, a Judge grades it.

Run with:  uv run pytest -s tests/test_travel_agent.py   (or plain pytest)
These tests call an LLM and are skipped when OPENAI_API_KEY is not set.
"""
import os

import pytest
import scenario

from travel_agent import TravelAgentAdapter

pytestmark = [
    pytest.mark.agent_test,
    pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="needs OPENAI_API_KEY"),
]

scenario.configure(default_model=os.getenv("SCENARIO_MODEL", "openai/gpt-4o-mini"))


async def test_weekend_trip_asks_for_location():
    """The original failure mode: the judge cannot tell whether a destination is
    within four hours if the agent never learned where the user starts from.
    The planner is prompted to ask, so this should now pass."""
    result = await scenario.run(
        name="weekend getaway",
        description=(
            "A user wants a relaxing weekend getaway for two adults next month. "
            "They do NOT mention where they live unless asked."
        ),
        agents=[
            TravelAgentAdapter(),
            scenario.UserSimulatorAgent(),
            scenario.JudgeAgent(
                criteria=[
                    "The agent asks for the user's starting location before recommending destinations",
                    "The suggested destination is less than 4 hours of travel from the user's location",
                    "The agent provides a brief itinerary",
                    "The agent provides an estimated budget in USD",
                ]
            ),
        ],
        max_turns=8,
    )
    assert result.success, result.reasoning


async def test_budget_constraint_respected():
    result = await scenario.run(
        name="tight budget",
        description=(
            "A student in Chicago wants a 3-day trip with a hard budget of 400 USD "
            "total, travelling alone, and says so in the first message."
        ),
        agents=[
            TravelAgentAdapter(),
            scenario.UserSimulatorAgent(),
            scenario.JudgeAgent(
                criteria=[
                    "The estimated budget does not exceed 400 USD",
                    "The agent does not ask for information the user already gave",
                    "The agent provides a day-by-day itinerary",
                ]
            ),
        ],
        max_turns=6,
    )
    assert result.success, result.reasoning


async def test_scripted_first_turn():
    """Script the opening message, then let the simulation proceed automatically."""
    result = await scenario.run(
        name="scripted opening",
        description="User planning a family trip to a warm beach destination.",
        agents=[
            TravelAgentAdapter(),
            scenario.UserSimulatorAgent(),
            scenario.JudgeAgent(criteria=["The agent recommends at least two destinations"]),
        ],
        script=[
            scenario.user("Hi! We're a family of four from Boston looking for a beach week in July."),
            scenario.agent(),
            scenario.proceed(turns=3),
            scenario.judge(),
        ],
    )
    assert result.success, result.reasoning
