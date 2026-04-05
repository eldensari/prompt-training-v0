"""
prompt-training-v0/benchmark.py

A/B experiment runner for Prompt Training.
  - A condition:  raw prompt -> agent execution directly
  - B1 condition: raw prompt -> PT (no situation updates) -> refined prompt -> agent
  - B2 condition: raw prompt -> PT (situation updates at every transition) -> refined prompt -> agent
  All conditions measure semantic entropy at every agent step.

Usage:
    python benchmark.py                          # Run all tasks, all conditions
    python benchmark.py --task 0                 # Specific task only
    python benchmark.py --condition A            # A condition only
    python benchmark.py --condition B1           # B1 condition only
    python benchmark.py --condition B2           # B2 condition only
    python benchmark.py --pt-model opus          # PT model (sonnet/opus/haiku/gpt/gemini)
    python benchmark.py --agent-model haiku      # Agent model
    python benchmark.py --cross-model            # Full cross-model matrix
    python benchmark.py --n-samples 3            # Fewer samples for quick tests

Environment variables (.env):
    ANTHROPIC_API_KEY=sk-ant-...
    OPENAI_API_KEY=sk-...
    GOOGLE_API_KEY=...
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from train import (
    measure_semantic_entropy,
    prompt_train,
    detect_loop,
    _call_llm,
    _count_tokens_approx,
)

load_dotenv(override=True)

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_TSV = RESULTS_DIR / "results.tsv"
ENTROPY_DIR = RESULTS_DIR / "entropy_curves"

TSV_HEADER = (
    "task_id\tcondition\tpt_model\tagent_model\tcompleted\tloop_count\t"
    "total_tokens\ttime_sec\tH_start\tH_end\tmean_velocity\tmin_acceleration\t"
    "spec_match\tpivots\terrors_recovered\thuman_interventions\t"
    "time_to_first_action\tsteps_taken"
)


def ensure_dirs():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ENTROPY_DIR.mkdir(parents=True, exist_ok=True)
    if not RESULTS_TSV.exists():
        RESULTS_TSV.write_text(TSV_HEADER + "\n", encoding="utf-8")


def load_tasks(path: str = "tasks.json") -> list[dict]:
    tasks_path = Path(__file__).parent / path
    with open(tasks_path, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Agent runner — executes a prompt step-by-step with entropy tracking
# ---------------------------------------------------------------------------

AGENT_SYSTEM = (
    "You are an autonomous agent executing a task step by step.\n"
    "At each step, decide and perform the next action toward completing the task.\n"
    "When you believe the task is complete, respond with exactly: [COMPLETE]\n"
    "If you are stuck and cannot proceed, respond with exactly: [STUCK]\n\n"
    "Be concrete and action-oriented. Do not repeat previous actions."
)


def run_agent(
    prompt: str,
    model: str,
    max_steps: int = 15,
    timeout_seconds: int = 300,
    n_samples: int = 10,
    expected_outputs: list[str] | None = None,
) -> dict:
    """Execute a prompt as an agent, measuring entropy at every step.

    Args:
        prompt: The prompt to execute (raw or refined).
        model: Agent model short name or ID.
        max_steps: Maximum execution steps before forced stop.
        timeout_seconds: Timeout in seconds.
        n_samples: Samples per entropy measurement.
        expected_outputs: Keywords to check for spec match.

    Returns:
        dict with all 12 metrics + execution trace.
    """
    start_time = time.time()
    total_tokens = 0
    entropy_history = []
    action_log = []
    loop_count = 0
    pivot_count = 0
    errors_recovered = 0
    first_action_time = None
    completed = False
    previous_action = ""

    # Measure initial entropy
    h0 = measure_semantic_entropy(
        f"Given this task, what would you do first?\n\n{prompt}",
        model, n_samples
    )
    entropy_history.append(h0["entropy"])
    total_tokens += h0.get("tokens_used", 0)

    execution_context = f"Task: {prompt}"

    for step in range(max_steps):
        elapsed = time.time() - start_time
        if elapsed > timeout_seconds:
            break

        # Ask agent for next action
        step_prompt = (
            f"{execution_context}\n\n"
            f"Step {step + 1}: What is your next action? "
            "If complete, respond [COMPLETE]. If stuck, respond [STUCK]."
        )
        try:
            action = _call_llm(step_prompt, model, system=AGENT_SYSTEM, temperature=0.3)
            total_tokens += _count_tokens_approx(step_prompt + action)
        except Exception as e:
            action = f"[ERROR: {e}]"
            errors_recovered += 1

        if first_action_time is None and not action.startswith("[ERROR"):
            first_action_time = time.time() - start_time

        # Check for completion
        if "[COMPLETE]" in action:
            completed = True
            action_log.append({"step": step + 1, "action": action, "status": "complete"})
            break

        if "[STUCK]" in action:
            action_log.append({"step": step + 1, "action": action, "status": "stuck"})
            break

        # Detect pivots (significant direction change from previous action)
        if previous_action and step > 0:
            pivot_check = (
                f"Is this action a significant change in direction from the previous action?\n"
                f"Previous: {previous_action[:200]}\n"
                f"Current: {action[:200]}\n"
                "Answer YES or NO only."
            )
            try:
                pivot_result = _call_llm(pivot_check, model, temperature=0.0)
                if pivot_result.strip().upper().startswith("YES"):
                    pivot_count += 1
            except Exception:
                pass

        previous_action = action
        action_log.append({"step": step + 1, "action": action, "status": "running"})
        execution_context += f"\n\nStep {step + 1} completed: {action}"

        # Measure entropy at this step
        h_step = measure_semantic_entropy(
            f"Given this execution state, what would you do next?\n\n{execution_context}",
            model, n_samples
        )
        entropy_history.append(h_step["entropy"])
        total_tokens += h_step.get("tokens_used", 0)

        # Loop detection
        loop_result = detect_loop(entropy_history)
        if loop_result["is_loop"]:
            loop_count += 1
            action_log[-1]["status"] = "loop_detected"
            # Try to break out by injecting awareness
            execution_context += (
                "\n\n[SYSTEM: A potential loop has been detected. "
                "Your entropy is not decreasing. Try a different approach.]"
            )

        if loop_result["is_complete"]:
            completed = True
            action_log[-1]["status"] = "entropy_converged"
            break

    end_time = time.time()
    total_time = end_time - start_time

    # Compute velocity and acceleration
    velocity = []
    acceleration = []
    if len(entropy_history) > 1:
        velocity = [entropy_history[i + 1] - entropy_history[i]
                    for i in range(len(entropy_history) - 1)]
    if len(velocity) > 1:
        acceleration = [velocity[i + 1] - velocity[i]
                        for i in range(len(velocity) - 1)]

    # Spec match — LLM-based semantic matching against expected outputs
    spec_match = 0.0
    if expected_outputs and action_log:
        full_output = " ".join(a["action"] for a in action_log)
        # Truncate to avoid exceeding context limits
        output_summary = full_output[:3000]
        matches = 0
        for expected in expected_outputs:
            match_prompt = (
                "Does the following agent output meaningfully address or cover "
                f"this expected output: \"{expected}\"?\n\n"
                f"Agent output:\n{output_summary}\n\n"
                "Answer YES or NO only."
            )
            try:
                verdict = _call_llm(match_prompt, model, temperature=0.0)
                if verdict.strip().upper().startswith("YES"):
                    matches += 1
            except Exception:
                pass
        spec_match = matches / len(expected_outputs)

    return {
        "completed": completed,
        "loop_count": loop_count,
        "total_tokens": total_tokens,
        "time_sec": round(total_time, 2),
        "H_start": entropy_history[0] if entropy_history else 0.0,
        "H_end": entropy_history[-1] if entropy_history else 0.0,
        "mean_velocity": float(np.mean(velocity)) if velocity else 0.0,
        "min_acceleration": float(np.min(acceleration)) if acceleration else 0.0,
        "spec_match": round(spec_match, 3),
        "pivots": pivot_count,
        "errors_recovered": errors_recovered,
        "human_interventions": 0,  # automated runs have no human intervention
        "time_to_first_action": round(first_action_time, 2) if first_action_time else 0.0,
        "steps_taken": len(action_log),
        "entropy_history": entropy_history,
        "velocity": velocity,
        "acceleration": acceleration,
        "action_log": action_log,
    }


# ---------------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------------

def run_experiment(
    task: dict,
    condition: str,
    pt_model: str = "sonnet",
    agent_model: str = "sonnet",
    n_samples: int = 10,
) -> dict:
    """Run a single experiment: one task under one condition.

    Args:
        task: Task dict from tasks.json.
        condition: "A", "B1", or "B2".
        pt_model: Model for Prompt Training (B1/B2 only).
        agent_model: Model for agent execution.
        n_samples: Entropy samples per step.

    Returns:
        Full result dict including PT results (if applicable) and agent results.
    """
    raw_prompt = task["raw_prompt"]
    max_steps = task.get("max_steps", 15)
    timeout = task.get("timeout_seconds", 300)
    expected = task.get("expected_outputs", [])

    print(f"  [{condition}] pt={pt_model}, agent={agent_model}")

    if condition == "A":
        # No PT — run agent directly on raw prompt
        agent_result = run_agent(
            raw_prompt, agent_model, max_steps, timeout, n_samples, expected
        )
        return {
            "task_id": task["id"],
            "condition": "A",
            "pt_model": "none",
            "agent_model": agent_model,
            "pt_result": None,
            **agent_result,
        }

    elif condition in ("B1", "B2"):
        # Run Prompt Training first — PT time does NOT count against agent timeout
        update_situation = (condition == "B2")
        pt_result = prompt_train(
            raw_prompt, model=pt_model, n_samples=n_samples,
            update_situation=update_situation,
        )

        # Run agent on refined prompt — timeout starts fresh from here
        agent_result = run_agent(
            pt_result["refined_prompt"], agent_model,
            max_steps, timeout, n_samples, expected
        )

        # Combine token counts (PT + agent) for total cost tracking
        agent_result["total_tokens"] += pt_result["total_tokens_used"]
        # Track PT time separately; agent time_sec is already agent-only
        agent_result["pt_time_sec"] = pt_result["pre_processing_time"]

        return {
            "task_id": task["id"],
            "condition": condition,
            "pt_model": pt_model,
            "agent_model": agent_model,
            "pt_result": pt_result,
            **agent_result,
        }

    else:
        raise ValueError(f"Unknown condition: {condition}. Use A, B1, or B2.")


def write_result_tsv(result: dict):
    """Append one result row to results.tsv."""
    row = (
        f"{result['task_id']}\t{result['condition']}\t{result['pt_model']}\t"
        f"{result['agent_model']}\t{result['completed']}\t{result['loop_count']}\t"
        f"{result['total_tokens']}\t{result['time_sec']}\t"
        f"{result['H_start']:.3f}\t{result['H_end']:.3f}\t"
        f"{result['mean_velocity']:.3f}\t{result['min_acceleration']:.3f}\t"
        f"{result['spec_match']:.3f}\t{result['pivots']}\t"
        f"{result['errors_recovered']}\t{result['human_interventions']}\t"
        f"{result.get('time_to_first_action', 0)}\t{result.get('steps_taken', 0)}"
    )
    with open(RESULTS_TSV, "a", encoding="utf-8") as f:
        f.write(row + "\n")


def save_entropy_curve(result: dict):
    """Save the entropy curve as JSON for later visualization."""
    filename = f"{result['task_id']}_{result['condition']}_{result['agent_model']}.json"
    filepath = ENTROPY_DIR / filename
    curve_data = {
        "task_id": result["task_id"],
        "condition": result["condition"],
        "pt_model": result["pt_model"],
        "agent_model": result["agent_model"],
        "entropy_history": result["entropy_history"],
        "velocity": result["velocity"],
        "acceleration": result["acceleration"],
    }
    if result.get("pt_result"):
        curve_data["pt_entropy_curve"] = result["pt_result"]["entropy_curve"]
        curve_data["pt_velocity"] = result["pt_result"]["velocity"]
        curve_data["pt_acceleration"] = result["pt_result"]["acceleration"]

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(curve_data, f, indent=2)


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def analyze_results():
    """Load results.tsv and print summary statistics."""
    if not RESULTS_TSV.exists():
        print("No results found.")
        return

    import csv
    rows = []
    with open(RESULTS_TSV, encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            rows.append(row)

    if not rows:
        print("No result rows found.")
        return

    print("\n=== Results Summary ===\n")

    # Group by condition
    conditions = {}
    for row in rows:
        cond = row["condition"]
        conditions.setdefault(cond, []).append(row)

    for cond, cond_rows in sorted(conditions.items()):
        n = len(cond_rows)
        completed = sum(1 for r in cond_rows if r["completed"] == "True")
        avg_loops = np.mean([int(r["loop_count"]) for r in cond_rows])
        avg_tokens = np.mean([int(r["total_tokens"]) for r in cond_rows])
        avg_time = np.mean([float(r["time_sec"]) for r in cond_rows])
        avg_h_start = np.mean([float(r["H_start"]) for r in cond_rows])
        avg_h_end = np.mean([float(r["H_end"]) for r in cond_rows])
        avg_spec = np.mean([float(r["spec_match"]) for r in cond_rows])

        print(f"Condition {cond} (n={n}):")
        print(f"  Completion rate: {completed}/{n} ({100*completed/n:.0f}%)")
        print(f"  Avg loop count:  {avg_loops:.1f}")
        print(f"  Avg tokens:      {avg_tokens:.0f}")
        print(f"  Avg time:        {avg_time:.1f}s")
        print(f"  Avg H_start:     {avg_h_start:.3f}")
        print(f"  Avg H_end:       {avg_h_end:.3f}")
        print(f"  Avg spec match:  {avg_spec:.3f}")
        print()


def plot_entropy_curves():
    """Generate entropy curve plots from saved JSON files."""
    import matplotlib.pyplot as plt

    json_files = list(ENTROPY_DIR.glob("*.json"))
    if not json_files:
        print("No entropy curve files found.")
        return

    fig, ax = plt.subplots(figsize=(12, 6))
    for jf in json_files:
        with open(jf, encoding="utf-8") as f:
            data = json.load(f)

        label = f"{data['task_id']}_{data['condition']}_{data['agent_model']}"

        # If PT was used, prepend the PT curve
        full_curve = []
        if "pt_entropy_curve" in data:
            full_curve.extend(data["pt_entropy_curve"])
            # Mark PT/agent boundary
            boundary = len(full_curve)
        full_curve.extend(data["entropy_history"])

        ax.plot(range(len(full_curve)), full_curve, marker="o", markersize=3, label=label)

    ax.set_xlabel("Step")
    ax.set_ylabel("Semantic Entropy (bits)")
    ax.set_title("Entropy Curves: A vs B1 vs B2")
    ax.legend(fontsize=7, loc="upper right")
    ax.grid(True, alpha=0.3)

    plot_path = RESULTS_DIR / "entropy_curves.png"
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    print(f"Plot saved: {plot_path}")
    plt.close()


# ---------------------------------------------------------------------------
# Cross-model matrix
# ---------------------------------------------------------------------------

CROSS_MODEL_MATRIX = [
    # (condition, pt_model, agent_model, label)
    ("A", "none", "sonnet", "A-Sonnet"),
    ("A", "none", "haiku", "A-Haiku"),
    ("A", "none", "opus", "A-Opus"),
    ("B2", "sonnet", "sonnet", "B-Same"),
    ("B2", "opus", "haiku", "B-Down"),
    ("B2", "haiku", "opus", "B-Up"),
    ("B2", "sonnet", "gpt", "B-Cross-GPT"),
    ("B2", "sonnet", "gemini", "B-Cross-Gemini"),
]


def run_cross_model(tasks: list[dict], n_samples: int = 10):
    """Run the full cross-model comparison matrix."""
    print("\n=== Cross-Model Matrix ===\n")
    for task in tasks:
        print(f"Task: {task['id']} — {task['raw_prompt'][:60]}...")
        for cond, pt_m, agent_m, label in CROSS_MODEL_MATRIX:
            print(f"  Running {label}...", end=" ", flush=True)
            try:
                result = run_experiment(
                    task, condition=cond, pt_model=pt_m,
                    agent_model=agent_m, n_samples=n_samples,
                )
                write_result_tsv(result)
                save_entropy_curve(result)
                status = "DONE" if result["completed"] else "INCOMPLETE"
                print(f"{status} (loops={result['loop_count']}, H={result['H_end']:.3f})")
            except Exception as e:
                print(f"ERROR: {e}")
        print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Prompt Training A/B Experiment Runner"
    )
    parser.add_argument("--task", type=int, default=None,
                        help="Run only this task index (0-based)")
    parser.add_argument("--condition", choices=["A", "B1", "B2"], default=None,
                        help="Run only this condition")
    parser.add_argument("--pt-model", default="sonnet",
                        help="Model for Prompt Training (sonnet/opus/haiku/gpt/gemini)")
    parser.add_argument("--agent-model", default="sonnet",
                        help="Model for agent execution")
    parser.add_argument("--cross-model", action="store_true",
                        help="Run full cross-model comparison matrix")
    parser.add_argument("--n-samples", type=int, default=10,
                        help="Number of samples per entropy measurement")
    parser.add_argument("--analyze", action="store_true",
                        help="Analyze existing results without running experiments")
    parser.add_argument("--plot", action="store_true",
                        help="Generate entropy curve plots")
    args = parser.parse_args()

    ensure_dirs()

    if args.analyze:
        analyze_results()
        return

    if args.plot:
        plot_entropy_curves()
        return

    tasks = load_tasks()

    if args.task is not None:
        if args.task >= len(tasks):
            print(f"Error: task index {args.task} out of range (0-{len(tasks)-1})")
            sys.exit(1)
        tasks = [tasks[args.task]]

    if args.cross_model:
        run_cross_model(tasks, args.n_samples)
        analyze_results()
        return

    conditions = [args.condition] if args.condition else ["A", "B1", "B2"]

    print(f"\n=== Prompt Training Benchmark ===")
    print(f"Tasks: {len(tasks)}, Conditions: {conditions}")
    print(f"PT model: {args.pt_model}, Agent model: {args.agent_model}")
    print(f"Samples: {args.n_samples}\n")

    for task in tasks:
        print(f"Task: {task['id']} ({task['domain']}) — {task['raw_prompt'][:60]}...")
        for condition in conditions:
            try:
                result = run_experiment(
                    task, condition=condition,
                    pt_model=args.pt_model,
                    agent_model=args.agent_model,
                    n_samples=args.n_samples,
                )
                write_result_tsv(result)
                save_entropy_curve(result)

                status = "COMPLETE" if result["completed"] else "INCOMPLETE"
                print(f"    -> {status} | loops={result['loop_count']} | "
                      f"tokens={result['total_tokens']} | "
                      f"H: {result['H_start']:.3f} -> {result['H_end']:.3f} | "
                      f"spec={result['spec_match']:.2f}")
            except Exception as e:
                print(f"    -> ERROR: {e}")
        print()

    analyze_results()

    # Generate plots if matplotlib is available
    try:
        plot_entropy_curves()
    except Exception:
        pass


if __name__ == "__main__":
    main()
