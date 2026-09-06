# Agent Scenario Testing

Test an LLM agent with **other agents**: a simulated user drives a
conversation with the agent under test, and a judge agent grades the transcript
against plain-language criteria. The agent under test here is a small
[CrewAI](https://github.com/crewAIInc/crewAI) travel planner; the simulation and
judging come from [LangWatch Scenario](https://github.com/langwatch/scenario);
[pytest](https://docs.pytest.org/) runs everything.

## Why

Classic tests pair a fixed input with an exact expected output. Agents answer in
natural language, so there is no single correct string to assert on, and a real
user rarely says everything in one message. Simulation testing fixes both
problems:

1. A **User Simulator Agent** plays a persona described in a sentence or two and
   keeps the conversation going for several turns.
2. The **agent under test** replies as it would in production.
3. A **Judge Agent** reads the whole exchange and decides whether each criterion
   was met, returning a pass/fail with reasoning.

The canonical failure this catches: a judge asked to verify "the destination is
less than 4 hours from the user" cannot do so if the planner never asked where
the user lives. The fix is a prompt change (ask for the starting location), and
the test now guards against regressions.

## Code map

```
agent-scenario-testing/
├── travel_agent/
│   ├── __init__.py          exports TravelPlanner, build_travel_crew, TravelAgentAdapter
│   ├── crew.py              CrewAI planner: one Agent + one Task; TravelPlanner.reply()
│   │                        turns the conversation into a transcript and runs the crew
│   └── adapter.py           TravelAgentAdapter(scenario.AgentAdapter) - the single call()
│                            method Scenario needs; accepts an injectable reply_fn for tests
├── tests/
│   ├── test_travel_agent.py end-to-end simulations (user simulator + judge); need an API key
│   └── test_adapter_offline.py  unit tests for transcript formatting and the adapter, no LLM
├── pytest.ini               asyncio mode + the agent_test marker
├── .env.example             placeholder env vars (copy to .env)
└── requirements.txt
```

How the pieces fit: `scenario.run()` alternates between the agents in its
`agents` list. Each turn it builds an `AgentInput` (full OpenAI-style message
history) and calls `TravelAgentAdapter.call()`, which formats the history as a
transcript and kicks off the crew. When the simulator decides the conversation
is done (or `max_turns` is hit), the judge is asked for a verdict.

```mermaid
flowchart LR
    T[pytest test] -->|scenario.run| S[Scenario executor]
    S -->|turn| U[User Simulator Agent<br/>LLM plays the persona]
    S -->|turn| A[TravelAgentAdapter.call]
    A --> C[CrewAI Travel Planner crew]
    C --> A
    S -->|end of conversation| J[Judge Agent<br/>grades against criteria]
    J -->|success / reasoning| T
```

## Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # add OPENAI_API_KEY (used by CrewAI and Scenario)
export $(grep -v '^#' .env | xargs)

pytest tests/test_adapter_offline.py      # no network, runs in seconds
pytest -s tests/test_travel_agent.py      # full simulations, calls the LLM
# or: uv run pytest -s tests/test_travel_agent.py
```

`-s` lets Scenario print the live conversation and the judge's reasoning.
The simulation tests are skipped automatically when `OPENAI_API_KEY` is unset.
Any provider supported by LiteLLM works for the simulator/judge; set
`SCENARIO_MODEL` (for example `openai/gpt-4o-mini`) and `TRAVEL_AGENT_MODEL`
for the crew.

## Extending

- Add a scenario: copy one of the tests, change the `description` (the persona)
  and the judge `criteria`.
- Script part of the dialogue with `scenario.user(...)`, `scenario.agent()`,
  `scenario.proceed(turns=n)` and `scenario.judge()` when you need control over
  specific turns.
- Swap the agent: any callable that maps a message list to a reply can be passed
  to `TravelAgentAdapter(reply_fn=...)`, or subclass `scenario.AgentAdapter`
  directly.
