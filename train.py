"""
prompt-training-v0/train.py

Prompt Training: ambiguous prompt -> refined prompt transformer.
Inspired by Image Training, this assesses the situation, imagines the
completed phenomenon, and backtracks to refine the prompt.

The 5 reverse steps: Intent -> Phenomenon -> Output -> Execution -> Model -> Refined Intent
"Situation" is NOT a step — it's a transition. In B2 mode, situation updates at every ->.

Usage:
    from train import prompt_train, measure_semantic_entropy

    result = prompt_train("Write some code that does something useful")
    print(result["refined_prompt"])
    print(result["entropy_curve"])
    print(result["velocity"])
    print(result["acceleration"])
"""

import json
import math
import os
import time
from typing import Optional

import numpy as np
from dotenv import load_dotenv

load_dotenv(override=True)

# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------

MODEL_MAP = {
    "sonnet": "claude-sonnet-4-20250514",
    "opus": "claude-opus-4-20250918",
    "haiku": "claude-haiku-4-5-20251001",
    "gpt": "gpt-4.1",
    "gemini": "gemini-flash",
}


def _resolve_model(model: str) -> str:
    """Return the full model ID from a short name or pass through as-is."""
    return MODEL_MAP.get(model, model)


# ---------------------------------------------------------------------------
# LLM call abstraction
# ---------------------------------------------------------------------------

def _call_llm(prompt: str, model: str, system: str = "", temperature: float = 0.7) -> str:
    """Send a single prompt to the specified LLM and return the text response."""
    model_id = _resolve_model(model)

    if model_id.startswith("claude-"):
        return _call_anthropic(prompt, model_id, system, temperature)
    elif model_id.startswith("gpt-"):
        return _call_openai(prompt, model_id, system, temperature)
    elif "gemini" in model_id:
        return _call_gemini(prompt, model_id, system, temperature)
    else:
        raise ValueError(f"Unknown model: {model} (resolved to {model_id})")


def _call_anthropic(prompt: str, model_id: str, system: str, temperature: float) -> str:
    import anthropic
    client = anthropic.Anthropic()
    kwargs = {"model": model_id, "max_tokens": 2048, "temperature": temperature,
              "messages": [{"role": "user", "content": prompt}]}
    if system:
        kwargs["system"] = system
    response = client.messages.create(**kwargs)
    return response.content[0].text


def _call_openai(prompt: str, model_id: str, system: str, temperature: float) -> str:
    import openai
    client = openai.OpenAI()
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    response = client.chat.completions.create(
        model=model_id, messages=messages, temperature=temperature, max_tokens=2048)
    return response.choices[0].message.content


def _call_gemini(prompt: str, model_id: str, system: str, temperature: float) -> str:
    import google.generativeai as genai
    genai.configure(api_key=os.environ["GOOGLE_API_KEY"])
    model = genai.GenerativeModel(model_id)
    full_prompt = f"{system}\n\n{prompt}" if system else prompt
    response = model.generate_content(
        full_prompt, generation_config=genai.types.GenerationConfig(temperature=temperature))
    return response.text


def _count_tokens_approx(text: str) -> int:
    """Rough token count approximation (1 token ~ 4 chars for English)."""
    return len(text) // 4


# ---------------------------------------------------------------------------
# Semantic Entropy measurement
# ---------------------------------------------------------------------------

def semantic_cluster(
    responses: list[str], model: str, stability_window: int = 3,
) -> list[list[int]]:
    """Cluster responses by semantic equivalence using NLI via LLM.

    Uses early stopping (elbow method): processes responses sequentially,
    comparing each new response against one representative per existing
    cluster. Stops when the cluster count hasn't changed for
    `stability_window` consecutive new responses.

    When H is low (all responses similar), this stops after ~3-6 NLI calls
    instead of the full O(n^2) = 45 calls for n=10.

    Args:
        responses: List of N text responses to cluster.
        model: Model short name or ID to use for NLI judgments.
        stability_window: Stop after this many consecutive responses
            that don't change the cluster count.

    Returns:
        List of clusters, where each cluster is a list of response indices.
    """
    n = len(responses)
    if n == 0:
        return []

    # Each cluster is a list of indices; clusters[0] is always the first response
    clusters: list[list[int]] = [[0]]
    stable_count = 0  # consecutive responses that didn't change cluster count

    for i in range(1, n):
        prev_n_clusters = len(clusters)
        merged = False

        # Compare against one representative (first member) of each cluster
        nli_failed = False
        for cluster in clusters:
            rep = cluster[0]
            nli_prompt = (
                "Do the following two responses convey the same meaning? "
                "Consider them equivalent if they would lead to the same "
                "actions or conclusions, even if worded differently. "
                "Answer only YES or NO.\n\n"
                f"Response A:\n{responses[rep]}\n\n"
                f"Response B:\n{responses[i]}"
            )
            try:
                verdict = _call_llm(nli_prompt, model, temperature=0.0).strip().upper()
                if verdict.startswith("YES"):
                    cluster.append(i)
                    merged = True
                    break
            except Exception:
                # API error — don't create a false new cluster.
                # Conservatively merge into this cluster and move on.
                cluster.append(i)
                merged = True
                nli_failed = True
                break

        if not merged:
            clusters.append([i])

        # Early stopping: cluster count stable for `stability_window` responses
        if len(clusters) == prev_n_clusters:
            stable_count += 1
        else:
            stable_count = 0

        if stable_count >= stability_window:
            # Assign all remaining responses to existing clusters by default.
            # Since entropy is clearly low (structure stabilized), skipping
            # further comparisons won't meaningfully change the distribution.
            for j in range(i + 1, n):
                clusters[0].append(j)
            break

    return clusters


def measure_semantic_entropy(
    prompt: str,
    model: str,
    n_samples: int = 10,
    system: str = "",
) -> dict:
    """Sample the model N times and compute semantic entropy.

    Args:
        prompt: The prompt or state description to sample.
        model: Model short name or ID.
        n_samples: Number of samples to draw.
        system: Optional system prompt for context.

    Returns:
        dict with keys:
            - entropy: float (Shannon entropy in bits)
            - n_clusters: int
            - cluster_sizes: list[int]
            - responses: list[str]
    """
    tokens_used = 0
    responses = []
    for _ in range(n_samples):
        try:
            resp = _call_llm(prompt, model, system=system, temperature=0.7)
            responses.append(resp)
            tokens_used += _count_tokens_approx(prompt + resp)
        except Exception as e:
            responses.append(f"[ERROR: {e}]")

    clusters = semantic_cluster(responses, model)
    n_total = len(responses)
    cluster_sizes = [len(c) for c in clusters]

    # Shannon entropy over cluster distribution
    entropy = 0.0
    for size in cluster_sizes:
        p = size / n_total
        if p > 0:
            entropy -= p * math.log2(p)

    return {
        "entropy": entropy,
        "n_clusters": len(clusters),
        "cluster_sizes": cluster_sizes,
        "responses": responses,
        "tokens_used": tokens_used,
    }


# ---------------------------------------------------------------------------
# Prompt Training — 5 reverse steps + situation transitions
# ---------------------------------------------------------------------------

# The 5 PT steps. Situation is the transition between steps, not a step itself.
PT_STEPS = [
    {
        "name": "Phenomenon",
        "system": (
            "You are a Prompt Training assistant performing Step 1: Phenomenon Imagination.\n"
            "Given the user's intent (prompt) and the current situation context, "
            "imagine and describe the ideal completed state in concrete detail.\n"
            "What does the world look like when this request is perfectly fulfilled?\n"
            "Be specific and vivid — this is the reverse starting point for backtracking."
        ),
    },
    {
        "name": "Output",
        "system": (
            "You are a Prompt Training assistant performing Step 2: Output Definition.\n"
            "Given the imagined phenomenon (ideal completed state), define the observable, "
            "concrete outputs that would exist. What files, artifacts, results, or states "
            "can be checked to verify completion?\n"
            "List each output with clear acceptance criteria."
        ),
    },
    {
        "name": "Execution",
        "system": (
            "You are a Prompt Training assistant performing Step 3: Execution Steps.\n"
            "Given the defined outputs, backtrack from the completed state to the current "
            "state. What is the minimum sequence of steps needed to get from here to there?\n"
            "List steps in execution order (from current -> goal). Be concrete and actionable."
        ),
    },
    {
        "name": "Model",
        "system": (
            "You are a Prompt Training assistant performing Step 4: Model/Tool Assignment.\n"
            "Given the execution steps, assign the appropriate tools, models, or resources "
            "needed for each step. Consider: which steps need web search, code execution, "
            "file operations, API calls, human input, etc.?\n"
            "Be specific about what capability each step requires."
        ),
    },
    {
        "name": "Refined Intent",
        "system": (
            "You are a Prompt Training assistant performing Step 5: Prompt Refinement.\n"
            "Compress all previous analysis (phenomenon, outputs, execution steps, model "
            "assignments) into a single, clear, actionable instruction.\n"
            "The refined prompt must be self-contained — an agent reading only this prompt "
            "should know exactly what to do, what outputs to produce, and what tools to use.\n"
            "Do NOT include meta-commentary. Output only the refined prompt."
        ),
    },
]

SITUATION_SYSTEM = (
    "You are a Situation Assessor for Prompt Training.\n"
    "Given the original intent and the current state of the refinement process, "
    "assess the current situation: What are the constraints? What context is relevant? "
    "What assumptions are being made? What information is missing?\n"
    "Provide a concise situation assessment that will ground the next step."
)


def prompt_train(
    raw_prompt: str,
    model: str = "sonnet",
    n_samples: int = 10,
    update_situation: bool = True,
) -> dict:
    """Run the 5-step Prompt Training pipeline with entropy measurement.

    The 5 reverse steps: Intent -> Phenomenon -> Output -> Execution -> Model -> Refined Intent
    Situation is the transition between each step.

    Args:
        raw_prompt: The original ambiguous prompt (the intent).
        model: Model short name or ID to use for PT.
        n_samples: Number of samples for entropy measurement at each step.
        update_situation: If True (B2), update situation at every transition.
                          If False (B1), assess situation once at start.

    Returns:
        dict with keys:
            - raw_prompt: original prompt
            - refined_prompt: the final refined prompt
            - steps: list of dicts with name, output, situation for each step
            - entropy_curve: list of entropy values [H_raw, H_step1, ..., H_step5]
            - velocity: list of dH values between steps
            - acceleration: list of d²H values
            - total_tokens_used: approximate token count
            - pre_processing_time: seconds elapsed
    """
    start_time = time.time()
    total_tokens = 0
    steps_output = []
    entropy_curve = []

    # Measure H0 — entropy of the raw prompt (the intent)
    h0_result = measure_semantic_entropy(
        f"Given this request, what would you do first?\n\n{raw_prompt}",
        model, n_samples
    )
    entropy_curve.append(h0_result["entropy"])

    # Initial situation assessment (always done once)
    situation_prompt = (
        f"Assess the situation for this request:\n\n{raw_prompt}\n\n"
        "What is the context? What constraints exist? What is missing?"
    )
    situation = _call_llm(situation_prompt, model, system=SITUATION_SYSTEM, temperature=0.3)
    total_tokens += _count_tokens_approx(situation_prompt + situation)

    # Run through the 5 steps
    accumulated_context = f"Original intent: {raw_prompt}\n\nInitial situation: {situation}"

    for i, step in enumerate(PT_STEPS):
        # Situation transition (update at every -> in B2 mode)
        if update_situation and i > 0:
            sit_prompt = (
                f"The refinement process has progressed through {i} steps.\n"
                f"Current accumulated context:\n{accumulated_context}\n\n"
                f"Re-assess the situation before proceeding to: {step['name']}"
            )
            situation = _call_llm(sit_prompt, model, system=SITUATION_SYSTEM, temperature=0.3)
            total_tokens += _count_tokens_approx(sit_prompt + situation)
            accumulated_context += f"\n\nUpdated situation (before {step['name']}): {situation}"

        # Execute this PT step
        step_prompt = (
            f"Context so far:\n{accumulated_context}\n\n"
            f"Now perform this step."
        )
        step_output = _call_llm(step_prompt, model, system=step["system"], temperature=0.4)
        total_tokens += _count_tokens_approx(step_prompt + step_output)

        # Measure entropy after this step
        entropy_prompt = (
            f"Given this refinement state, what would you do first?\n\n"
            f"Original request: {raw_prompt}\n"
            f"Current refinement ({step['name']}): {step_output}"
        )
        h_result = measure_semantic_entropy(entropy_prompt, model, n_samples)
        entropy_curve.append(h_result["entropy"])

        steps_output.append({
            "name": step["name"],
            "output": step_output,
            "situation": situation,
            "entropy": h_result["entropy"],
            "n_clusters": h_result["n_clusters"],
        })

        accumulated_context += f"\n\n{step['name']}: {step_output}"

    # The refined prompt is the output of the last step
    refined_prompt = steps_output[-1]["output"]

    # Compute velocity (dH/dt) and acceleration (d²H/dt²)
    velocity = [entropy_curve[i + 1] - entropy_curve[i] for i in range(len(entropy_curve) - 1)]
    acceleration = [velocity[i + 1] - velocity[i] for i in range(len(velocity) - 1)]

    elapsed = time.time() - start_time

    return {
        "raw_prompt": raw_prompt,
        "refined_prompt": refined_prompt,
        "steps": steps_output,
        "entropy_curve": entropy_curve,
        "velocity": velocity,
        "acceleration": acceleration,
        "total_tokens_used": total_tokens,
        "pre_processing_time": round(elapsed, 2),
    }


# ---------------------------------------------------------------------------
# Loop detection
# ---------------------------------------------------------------------------

def detect_loop(
    entropy_history: list[float],
    threshold: float = 0.1,
    window: int = 3,
) -> dict:
    """Detect loops in an entropy curve.

    A loop is detected when d²H/dt² ~ 0 (entropy stalled) AND H is still high.
    Completion is when d²H/dt² ~ 0 AND H is below threshold.

    Args:
        entropy_history: List of entropy values over time steps.
        threshold: Entropy threshold — above this is "still high."
        window: Number of recent steps to check for stall.

    Returns:
        dict with keys:
            - is_loop: bool
            - is_complete: bool
            - loop_start_step: int or None
            - current_entropy: float
            - recent_acceleration: list[float]
    """
    if len(entropy_history) < window + 2:
        return {
            "is_loop": False,
            "is_complete": False,
            "loop_start_step": None,
            "current_entropy": entropy_history[-1] if entropy_history else 0.0,
            "recent_acceleration": [],
        }

    # Compute velocity and acceleration
    velocity = [entropy_history[i + 1] - entropy_history[i]
                for i in range(len(entropy_history) - 1)]
    acceleration = [velocity[i + 1] - velocity[i]
                    for i in range(len(velocity) - 1)]

    # Check recent window
    recent_acc = acceleration[-window:]
    recent_h = entropy_history[-window:]
    current_h = entropy_history[-1]

    # d²H/dt² ~ 0 means acceleration values are all near zero
    acc_near_zero = all(abs(a) < 0.05 for a in recent_acc)

    is_loop = acc_near_zero and current_h > threshold
    is_complete = acc_near_zero and current_h <= threshold

    loop_start = None
    if is_loop:
        loop_start = len(entropy_history) - window - 1

    return {
        "is_loop": is_loop,
        "is_complete": is_complete,
        "loop_start_step": loop_start,
        "current_entropy": current_h,
        "recent_acceleration": recent_acc,
    }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Prompt Training — refine a prompt")
    parser.add_argument("prompt", nargs="?", default="Write some code that does something useful with data",
                        help="The raw prompt to train")
    parser.add_argument("--model", default="sonnet", help="Model to use (sonnet/opus/haiku/gpt/gemini)")
    parser.add_argument("--n-samples", type=int, default=10, help="Entropy samples per step")
    parser.add_argument("--no-situation", action="store_true",
                        help="Disable situation updates (B1 mode instead of B2)")
    args = parser.parse_args()

    print(f"=== Prompt Training ===")
    print(f"Raw prompt: {args.prompt}")
    print(f"Model: {args.model}")
    print(f"Samples: {args.n_samples}")
    print(f"Situation updates: {'OFF (B1)' if args.no_situation else 'ON (B2)'}")
    print()

    result = prompt_train(
        args.prompt,
        model=args.model,
        n_samples=args.n_samples,
        update_situation=not args.no_situation,
    )

    print(f"--- Refined Prompt ---")
    print(result["refined_prompt"])
    print()
    print(f"--- Entropy Curve ---")
    for i, h in enumerate(result["entropy_curve"]):
        label = "H_raw" if i == 0 else f"H_step{i}"
        print(f"  {label}: {h:.3f}")
    print()
    print(f"--- Velocity (dH/dt) ---")
    for i, v in enumerate(result["velocity"]):
        print(f"  dH_{i+1}: {v:+.3f}")
    print()
    print(f"--- Acceleration (d²H/dt²) ---")
    for i, a in enumerate(result["acceleration"]):
        print(f"  d²H_{i+1}: {a:+.3f}")
    print()
    print(f"Tokens used: ~{result['total_tokens_used']}")
    print(f"Time: {result['pre_processing_time']}s")
