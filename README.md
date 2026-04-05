# prompt-training-v0

**Prompt Training reduces agent loops through semantic entropy reduction.**

An ambiguous prompt given directly to an agent leads to high loop rates. Prompt Training
pre-processes the prompt to lower semantic entropy before execution, significantly reducing
loop frequency. This project provides the experimental framework to verify that hypothesis.

## Core Hypothesis

Comparing condition A (raw prompt -> agent) vs condition B (raw prompt -> Prompt Training ->
refined prompt -> agent): condition B shows significantly fewer infinite loops.

## How It Works

PT uses 5 reverse steps: **Intent -> Phenomenon -> Output -> Execution -> Model -> Refined Intent**

"Situation" is not a step — it's the transition between steps. In B2 condition, the situation
layer is updated at every transition, grounding each step in current reality.

Both raw and refined prompts represent "intent." PT doesn't change what you want — it lowers
the entropy of the same intent.

### Semantic Entropy Measurement

At each step, the same prompt/state is sampled N times. Responses are clustered via NLI
(asking the LLM "do these two responses mean the same thing?"), then Shannon entropy is
computed over the cluster distribution:

```
H = -Sum p(c) * log2(p(c))
```

- All answers different -> H is high (ambiguous)
- All answers same -> H ~ 0 (clear)

### Loop Detection

- **Loop**: d²H/dt² ~ 0 AND H > threshold (entropy stalled but still high)
- **Completion**: d²H/dt² ~ 0 AND H < threshold (entropy converged to low value)

## Three Conditions

| Condition | Description |
|-----------|-------------|
| A | No PT — raw prompt goes directly to agent |
| B1 | PT without situation updates (situation assessed once at start) |
| B2 | PT with situation updates at every transition between steps |

## Quick Start

```bash
cd prompt-training-v0
cp .env.example .env
# Edit .env with your API keys

pip install -e .

# Run a quick test
python benchmark.py --task 0 --condition A --n-samples 3

# Run all conditions for a task
python benchmark.py --task 0

# Run cross-model matrix
python benchmark.py --cross-model --n-samples 5
```

## CLI Options

```
python benchmark.py [options]

--task N              Run only task N (0-indexed)
--condition A|B1|B2   Run only this condition
--pt-model MODEL      PT model (sonnet/opus/haiku/gpt/gemini)
--agent-model MODEL   Agent model (sonnet/opus/haiku/gpt/gemini)
--cross-model         Run full cross-model matrix
--n-samples N         Entropy samples per step (default: 10)
```

## 12 Metrics

**Result metrics (post-execution):**

| # | Metric | Measures |
|---|--------|----------|
| 1 | Loop count | Repeated action cycles |
| 2 | Token usage | Cost efficiency |
| 3 | Task completion rate | Success/failure |
| 4 | Completion time | Speed |
| 5 | Time to first meaningful action | Startup efficiency |
| 6 | Pivot count | Wasted exploration |
| 7 | Spec match score | Output quality |
| 8 | Error recovery rate | Robustness |
| 9 | Human intervention count | Autonomy |

**Process metrics (real-time during execution):**

| # | Metric | Measures |
|---|--------|----------|
| 10 | H (entropy) | Uncertainty level at each step |
| 11 | dH/dt (velocity) | Entropy reduction rate between steps |
| 12 | d²H/dt² (acceleration) | Acceleration/deceleration of reduction |

## File Structure

```
prompt-training-v0/
├── README.md           <- This file
├── program.md          <- Research direction document
├── train.py            <- PT engine + entropy measurement
├── benchmark.py        <- A/B experiment runner + metric measurement
├── tasks.json          <- Test task set
├── results/            <- Auto-saved experiment results
│   ├── results.tsv
│   └── entropy_curves/
├── pyproject.toml
└── .env.example        <- API key template
```

## Supported Models

| Short Name | Model ID |
|------------|----------|
| sonnet | claude-sonnet-4-20250514 |
| opus | claude-opus-4-20250918 |
| haiku | claude-haiku-4-5-20251001 |
| gpt | gpt-4.1 |
| gemini | gemini-flash |

## License

MIT
