# prompt-training — program.md

This project experimentally verifies whether "training a prompt can reduce infinite loops in agents."

## Core Idea

Just as Image Training trains images, Prompt Training trains prompts.
Assess the situation, imagine the completed phenomenon, and backtrack to refine.

## Why does PT use 5 reverse steps?

The 5 steps follow a reverse reasoning chain:

**Intent -> Phenomenon -> Output -> Execution -> Model -> Refined Intent**

The raw prompt IS the intent. The refined prompt is also intent — PT does not change
what you want, it lowers the entropy of the same intent.

"Situation" is NOT a step — it is the transition (the arrows). In B2 condition,
the situation layer is updated at every transition, grounding each step in reality.

### Why situation matters

No matter how brilliant an imagination, it cannot be executed without being grounded in reality.

Situation assessment grounds each transition between steps.
When a professional athlete receives the instruction "score a goal," they first assess
the current game situation (score, remaining time, opponent formation, their own stamina)
and then imagine the best play on top of that. A novice imagines "a cool goal" without
situation assessment, so execution doesn't match.

The more trained and refined this situation layer is, the higher the precision of imagination.
Given the same "I want to reduce waste":
  - Rich situation: "3 cards, US-based, subscription tracking purpose, monthly budget under $20"
    -> Imagination: "A state where Rocket Money has extracted the subscription list"
  - Poor situation: "has cards, wants to reduce something"
    -> Imagination: "something reduced" (vague -> high entropy)

The richness of the situation layer determines the entropy of imagination.

## The 5-Step Principle

Step 1 (Phenomenon) — Imagine the ideal completed state on top of situation context. The reverse starting point.
Step 2 (Output) — Concretize the imagination into observable outputs.
Step 3 (Execution) — Backtrack the path from current state to the imagined state.
Step 4 (Model) — Assign tools/models needed for each execution step.
Step 5 (Refined Intent) — Compress everything above into a single clear instruction.

Situation transitions (->): Between each step, assess the current context, constraints,
and preconditions. In B2 condition, this situation layer is explicitly updated at every
transition. In B1 condition, situation is assessed once at the start but not updated.

The primary cause of LLM agent failure is not during execution but before execution.
An ambiguous prompt has high semantic entropy, which increases the variance of agent behavior.
Prompt Training stepwise reduces the semantic entropy of a prompt,
allowing the agent to begin execution in a convergence-ready region.

## Experiment Flow

1. Load tasks from tasks.json
2. Run each task under A, B1, B2 conditions
3. Measure semantic entropy at every step
4. Record 12 metrics
5. Compare A vs B1 vs B2

## Three Conditions

- **A (baseline)**: Raw prompt -> agent execution directly
- **B1 (PT without situation updates)**: Raw prompt -> 5-step PT (situation assessed once) -> refined prompt -> agent
- **B2 (PT with situation updates)**: Raw prompt -> 5-step PT (situation updated at every transition) -> refined prompt -> agent

## What You Can Modify

- Step-level system prompts in train.py (refinement strategy changes)
- Task set in tasks.json (add new tasks)
- Agent execution logic in benchmark.py

## What You Cannot Modify

- measure_semantic_entropy() function (measurement standard must be unified)
- The 12 metric definitions
- A/B/B2 experiment structure

## Contribution Method

"I changed Step 2 of Prompt Training like this and the loop rate dropped further"
-> Modify the step 2 system prompt in train.py and send a PR.
Run benchmark.py and attach results in results.tsv for comparison.
