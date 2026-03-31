"""
Self-evolving LLM-as-Judge module.

Each evolution round:
  1. Evaluate all (sample, template) pairs using judge with current principles.
  2. Compute Alignment Accuracy / FPR / Pearson correlation metrics.
  3. Filter high-confidence correct predictions and all errors.
  4. Summarise success patterns (from TP/TN) and failure patterns (from FP/FN).
  5. Ask the LLM to rewrite / refine the principles based on these patterns.
  6. Repeat for N rounds.

Self-evolution always uses use_baseline=True and use_principles=True (the "both"
configuration), ensuring that both components are actively used and refined.
"""
from __future__ import annotations

import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from tqdm import tqdm

PSEUDO_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PSEUDO_DIR.parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PSEUDO_DIR))

from judge import generate_baseline, llm_as_judge, INITIAL_PRINCIPLES

try:
    from scipy.stats import pearsonr as _scipy_pearsonr
    def _pearsonr(xs: List[float], ys: List[float]) -> float:
        if len(xs) < 2:
            return 0.0
        r, _ = _scipy_pearsonr(xs, ys)
        return float(r)
except ImportError:
    def _pearsonr(xs: List[float], ys: List[float]) -> float:
        n = len(xs)
        if n < 2:
            return 0.0
        mx, my = sum(xs) / n, sum(ys) / n
        num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        den = math.sqrt(
            sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys)
        )
        return num / den if den else 0.0

DEFAULT_PER_SAMPLE = PSEUDO_DIR / "per_sample.jsonl"
DEFAULT_MANIFEST   = PSEUDO_DIR / "template_manifest.json"

# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────

def load_per_sample(path: Path = None) -> List[dict]:
    path = path or DEFAULT_PER_SAMPLE
    samples = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    return samples


def load_template_manifest(path: Path = None) -> dict:
    path = path or DEFAULT_MANIFEST
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)

# ─────────────────────────────────────────────────────────────────────────────
# Evaluation (always baseline=True, principles=True for evolution)
# ─────────────────────────────────────────────────────────────────────────────

def _eval_one_sample(
    sample: dict,
    llm: Any,
    abstracted: dict,
    instantiated: dict,
    principles: str,
) -> List[dict]:
    """Process a single sample: generate baseline once, then judge all templates."""
    instance_id      = sample["instance_id"]
    dataset_row      = sample["dataset_row"]
    active_templates = sample.get("active_templates", [])
    correct_set      = set(sample.get("correct_templates", []))

    baseline = generate_baseline(llm, dataset_row)
    rows: List[dict] = []

    for tmpl_id in active_templates:
        workflow = instantiated.get(tmpl_id)
        abstract = abstracted.get(tmpl_id)
        if workflow is None:
            continue

        gt_label = tmpl_id in correct_set
        predicted, confidence, details = llm_as_judge(
            llm=llm,
            dataset_row=dataset_row,
            workflow=workflow,
            abstract_workflow=abstract,
            use_baseline=True,
            use_principles=True,
            principles=principles,
            precomputed_baseline=baseline,
        )
        rows.append({
            "instance_id": instance_id,
            "template_id": tmpl_id,
            "gt_label":    gt_label,
            "predicted":   predicted,
            "confidence":  confidence,
            "details":     details,
            "dataset_row": dataset_row,
            "workflow":    workflow,
            "abstract":    abstract,
            "baseline":    baseline,
        })
    return rows


def evaluate_all_samples(
    llm: Any,
    samples: List[dict],
    manifest: dict,
    principles: str,
    max_samples: Optional[int] = None,
    n_workers: int = 8,
    verbose: bool = True,
) -> List[dict]:
    """
    Run the judge (use_baseline=True, use_principles=True) on every
    (sample, template) pair, using a thread pool for parallel API calls.

    Parameters
    ----------
    n_workers   Number of concurrent threads (default 8). Tune down if the
                API endpoint enforces a strict QPS limit.

    Returns a list of result dicts:
        instance_id, template_id, gt_label, predicted, confidence, details,
        dataset_row, workflow, abstract, baseline
    """
    if max_samples is not None:
        samples = samples[:max_samples]

    abstracted   = manifest.get("abstract", {})
    instantiated = manifest.get("instantiated", {})
    results: List[dict] = []

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futures = {
            pool.submit(_eval_one_sample, s, llm, abstracted, instantiated, principles): s
            for s in samples
        }
        pbar = tqdm(as_completed(futures), total=len(futures),
                    desc="Evaluating", disable=not verbose)
        for fut in pbar:
            try:
                results.extend(fut.result())
            except Exception as exc:
                sample = futures[fut]
                print(f"[Warn] {sample.get('instance_id')} failed: {exc}")

    return results

# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────

def compute_metrics(results: List[dict]) -> dict:
    """
    Compute three evaluation metrics:

    Alignment Accuracy (AA ↑)
        Among all GT=True pairs, the fraction predicted SUCCEED.
        High AA means the judge correctly identifies working workflows.

    False Positive Rate (FPR ↓)
        Among all GT=False pairs, the fraction predicted SUCCEED.
        Low FPR means the judge rarely approves broken workflows.

    Pearson r
        Correlation between the judge's continuous confidence-score and the
        binary GT label.  Confidence-score = confidence when predicting SUCCEED,
        (1 - confidence) when predicting FAIL, so it lives in [0, 1].
    """
    true_total  = sum(1 for r in results if r["gt_label"])
    false_total = sum(1 for r in results if not r["gt_label"])

    tp = sum(1 for r in results if r["gt_label"]     and     r["predicted"])
    fp = sum(1 for r in results if not r["gt_label"] and     r["predicted"])
    tn = sum(1 for r in results if not r["gt_label"] and not r["predicted"])
    fn = sum(1 for r in results if r["gt_label"]     and not r["predicted"])

    aa  = tp / true_total  if true_total  else 0.0
    fpr = fp / false_total if false_total else 0.0

    pred_scores = [
        r["confidence"] if r["predicted"] else 1.0 - r["confidence"]
        for r in results
    ]
    gt_scores = [1.0 if r["gt_label"] else 0.0 for r in results]
    pearson_r = _pearsonr(pred_scores, gt_scores)

    return {
        "alignment_accuracy": aa,
        "false_positive_rate": fpr,
        "pearson_r": pearson_r,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "n_positive": true_total,
        "n_negative": false_total,
        "n_total": len(results),
    }

# ─────────────────────────────────────────────────────────────────────────────
# Principle evolution
# ─────────────────────────────────────────────────────────────────────────────

_EVOLVE_PROMPT = """\
# Task: Refine SQL Pipeline Judge Evaluation Principles

You are improving the principles used by an LLM to judge whether Text-to-SQL
actor workflows will SUCCEED or FAIL.  The judge has access to (a) the task
context, (b) the workflow to evaluate, and (c) a reference baseline workflow.

## Current performance
  AA (Alignment Accuracy) = {aa:.1%}  — fraction of GT=SUCCEED correctly predicted SUCCEED
  FPR (False Positive Rate) = {fpr:.1%} — fraction of GT=FAIL incorrectly predicted SUCCEED
  FN count = {fn_count}  |  FP count = {fp_count}
{bias_advisory}
## Revision rules (always apply):
  A. You MAY add a new FAIL condition ONLY IF you can cite ≥ 3 FP examples
     that share the exact structural pattern.
  B. You MUST add at least one new positive indicator (success signal) if
     FN count ≥ 3.
  C. You MUST remove or soften any FAIL condition whose reasoning appears in
     ≥ 2 FN examples (judge used it to wrongly reject a working workflow).
  D. Only the three HARD RULES (no generator / parallel branch without Select /
     type-flow break) may use "automatic FAIL". All else must be probabilistic.

## Current Principles
{current_principles}

─────────────────────────────────────────────────────────────────
## Evidence from this round (confidence threshold ≥ {conf_thr:.1f})
─────────────────────────────────────────────────────────────────

### False Negatives — GT=SUCCEED but Predicted=FAIL  ← study these first
(What did the judge incorrectly penalise? Which principle caused the wrong verdict?)
{fn_block}

### True Positives — GT=SUCCEED, Predicted=SUCCEED (high-confidence correct)
(What structural patterns correlate with correctly identified successes?)
{tp_block}

### False Positives — GT=FAIL but Predicted=SUCCEED
(Add a new FAIL rule only if ≥ 3 share a concrete structural pattern.)
{fp_block}

### True Negatives — GT=FAIL, Predicted=FAIL (high-confidence correct)
{tn_block}

─────────────────────────────────────────────────────────────────
## Output Rules
- Output ONLY the final principles list, starting immediately with "1.".
- Do NOT include any preamble, analysis, rationale, section headers, or labels.
- Keep the total number of principles ≤ 8. Merge or delete where possible.
- Only the three hard rules may use "automatic FAIL"; all else must be probabilistic.
- Every principle must follow this exact three-line structure:

N. **The Principle of [Name]**
### Abstract Description: [one sentence]
### Why it Improves Success: [one sentence]
### Evaluation Guidance: [concrete, actionable rules]

"""

def _bias_advisory(aa: float, fpr: float, fn_count: int, fp_count: int) -> str:
    """Return a dynamic advisory paragraph based on current metrics."""
    if aa < 0.15:
        return (
            "⚠ SEVERE FN BIAS: AA is critically low. The principles are too restrictive.\n"
            "  • Primary objective: REDUCE FALSE NEGATIVES.\n"
            "  • Do NOT add any new FAIL conditions this round.\n"
            "  • Focus entirely on positive success indicators.\n"
        )
    if aa < 0.40 and fn_count > fp_count * 2:
        return (
            "⚠ MODERATE FN BIAS: More FN than FP. Principles still too restrictive.\n"
            "  • Primary objective: reduce FN while keeping FPR controlled.\n"
            "  • Soften any condition cited in FN reasoning (Rule C).\n"
        )
    if fpr > 0.20 and fp_count > fn_count * 2:
        return (
            "⚠ FP BIAS: FPR is high. Principles may be too permissive.\n"
            "  • Primary objective: add discriminative FAIL conditions backed by FP evidence.\n"
            "  • Do not soften existing conditions unless they clearly cause FN.\n"
        )
    return (
        "✓ BALANCED: AA and FPR are both reasonable. Fine-tune based on error patterns.\n"
        "  • Focus on the highest-confidence errors in both FN and FP buckets.\n"
    )

_EXAMPLE_FMT = """\
  [{i}] Q: {question}
       Complexity={complexity}, Style={style}, DB={db_size} cols
       Workflow : {workflow}
       Abstract : {abstract}
       Baseline : {baseline}
       Reasoning: {reasoning}
"""


def _fmt_examples(examples: List[dict], n: int = 4) -> str:
    if not examples:
        return "  (none)\n"
    lines = []
    for i, e in enumerate(examples[:n], 1):
        row = e["dataset_row"]
        lines.append(_EXAMPLE_FMT.format(
            i=i,
            question=str(row.get("question", ""))[:100],
            complexity=row.get("sql_complexity", "?"),
            style=row.get("question_style", "?"),
            db_size=row.get("db_size", "?"),
            workflow=e["workflow"],
            abstract=e["abstract"],
            baseline=e.get("baseline"),
            reasoning=str(e["details"].get("reasoning", ""))[:150],
        ))
    return "\n".join(lines)


def _select(results: List[dict], cond, conf_thr: float = 0.0) -> List[dict]:
    filtered = [r for r in results if cond(r) and r["confidence"] >= conf_thr]
    filtered.sort(key=lambda r: r["confidence"], reverse=True)
    return filtered


def evolve_principles(
    llm: Any,
    results: List[dict],
    current_principles: str,
    conf_threshold: float = 0.65,
    n_examples: int = 6,
) -> str:
    """
    Use the LLM to refine principles based on this round's predictions.

    High-confidence correct predictions reveal what good principles capture.
    All errors (regardless of confidence) reveal where principles fail.
    n_examples increased to 6 to give the LLM a more representative error sample.
    """
    tp_ex = _select(results, lambda r: r["gt_label"]     and     r["predicted"], conf_threshold)
    tn_ex = _select(results, lambda r: not r["gt_label"] and not r["predicted"], conf_threshold)
    fn_ex = _select(results, lambda r: r["gt_label"]     and not r["predicted"])  # all FN
    fp_ex = _select(results, lambda r: not r["gt_label"] and     r["predicted"])  # all FP

    metrics = compute_metrics(results)
    aa      = metrics["alignment_accuracy"]
    fpr     = metrics["false_positive_rate"]
    fn_cnt  = metrics["fn"]
    fp_cnt  = metrics["fp"]

    prompt = _EVOLVE_PROMPT.format(
        current_principles=current_principles,
        conf_thr=conf_threshold,
        aa=aa,
        fpr=fpr,
        fn_count=fn_cnt,
        fp_count=fp_cnt,
        bias_advisory=_bias_advisory(aa, fpr, fn_cnt, fp_cnt),
        tp_block=_fmt_examples(tp_ex, n_examples),
        tn_block=_fmt_examples(tn_ex, n_examples),
        fn_block=_fmt_examples(fn_ex, n_examples),
        fp_block=_fmt_examples(fp_ex, n_examples),
    )

    try:
        new_principles = llm.complete(prompt).text.strip()
        # Sanity check: response must start with "1." (no preamble) and be
        # substantively long enough to be useful.
        import re as _re
        starts_clean = bool(_re.match(r'\s*1\.\s+\*\*', new_principles))
        has_numbered = bool(_re.search(r'^\s*\d+\.', new_principles, _re.MULTILINE))
        if (starts_clean or has_numbered) and len(new_principles) > 300:
            return new_principles
        print("[Evolve] Response did not look like valid principles; keeping current.")
    except Exception as exc:
        print(f"[Evolve] LLM call failed: {exc}")

    return current_principles


# ─────────────────────────────────────────────────────────────────────────────
# Main self-evolution loop
# ─────────────────────────────────────────────────────────────────────────────

def _composite_score(metrics: dict) -> float:
    """
    Scalar score used to compare principles across rounds.

    Higher is better.  AA is weighted 2× because the current pathology is
    severe FN bias (AA ≈ 0.05–0.08 while FPR ≈ 0.02–0.04).  A unit
    improvement in AA is worth twice a unit reduction in FPR at this regime.

      +2·AA  : primary objective — identify working workflows
      -FPR   : secondary constraint — avoid false approvals
      +r     : tertiary signal quality

    Range: [-1, 3].
    """
    return (
        2.0 * metrics["alignment_accuracy"]
        - metrics["false_positive_rate"]
        + metrics["pearson_r"]
    )


def run_self_evolution(
    llm: Any,
    n_rounds: int = 3,
    per_sample_path: Path = None,
    manifest_path: Path = None,
    output_dir: Path = None,
    initial_principles: str = None,
    max_samples: Optional[int] = None,
    verbose: bool = True,
) -> Tuple[str, List[dict]]:
    """
    Iteratively improve the evaluation principles.

    Each round's principles are preserved and validated via posterior metrics.
    The principles that achieve the best composite score across all rounds are
    selected as the final output (saved to ``evolved_principles.txt``).

    Composite score = AA - FPR + Pearson_r  (higher is better).

    Returns
    -------
    best_principles  str        — principles with the best posterior composite score
    round_metrics    List[dict] — per-round metrics for analysis
    """
    samples  = load_per_sample(per_sample_path)
    manifest = load_template_manifest(manifest_path)

    output_dir = Path(output_dir or PSEUDO_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    history_dir = output_dir / "history"
    history_dir.mkdir(parents=True, exist_ok=True)

    # ── Determine starting principles ────────────────────────────────────────
    # Priority: explicit arg > evolved_principles.txt (resume) > INITIAL_PRINCIPLES
    evolved_path = output_dir / "evolved_principles.txt"
    if initial_principles is not None:
        current_principles = initial_principles
        print("  Starting from provided initial_principles.")
    elif evolved_path.exists():
        current_principles = evolved_path.read_text(encoding="utf-8").strip()
        print(f"  Resuming from {evolved_path}")
    else:
        current_principles = INITIAL_PRINCIPLES
        print("  Starting from INITIAL_PRINCIPLES.")

    # ── Load existing history to determine next round index ──────────────────
    history_path = history_dir / "principles_history.json"
    if history_path.exists():
        with open(history_path, "r") as fh:
            history: List[dict] = json.load(fh)
        round_offset = max(c["round"] for c in history) if history else 0
        print(f"  Continuing from round {round_offset + 1} (history: {len(history)} entries).")
    else:
        history = []
        round_offset = 0

    round_metrics: List[dict] = []

    # checkpoint: list of {"round": int, "principles": str, "metrics": dict, "score": float}
    checkpoints: List[dict] = []

    for rnd in range(round_offset + 1, round_offset + n_rounds + 1):
        print(f"\n{'═'*62}")
        print(f"  Self-Evolution  Round {rnd}  (this session: {rnd - round_offset}/{n_rounds})")
        print(f"{'═'*62}")

        results = evaluate_all_samples(
            llm, samples, manifest,
            principles=current_principles,
            max_samples=max_samples,
            verbose=verbose,
        )
        metrics = compute_metrics(results)
        metrics["round"] = rnd
        round_metrics.append(metrics)

        score = _composite_score(metrics)
        print(
            f"  Alignment Accuracy : {metrics['alignment_accuracy']:.3f}  "
            f"(TP={metrics['tp']}, FN={metrics['fn']})"
        )
        print(
            f"  False Positive Rate: {metrics['false_positive_rate']:.3f}  "
            f"(FP={metrics['fp']}, TN={metrics['tn']})"
        )
        print(f"  Pearson r          : {metrics['pearson_r']:.3f}")
        print(f"  Composite score    : {score:.3f}  (AA - FPR + r)")

        # Persist this round's artefacts under history/
        with open(history_dir / f"evolution_round_{rnd}_metrics.json", "w") as fh:
            json.dump({"metrics": metrics, "composite_score": score,
                       "n_results": len(results)}, fh, indent=2)
        with open(history_dir / f"evolution_round_{rnd}_principles.txt", "w") as fh:
            fh.write(current_principles)

        # Record checkpoint: principles used this round + their posterior metrics
        checkpoints.append({
            "round":      rnd,
            "principles": current_principles,
            "metrics":    metrics,
            "score":      score,
        })

        # Evolve → candidate principles for next round (not yet validated)
        if rnd < round_offset + n_rounds:
            print(f"\n  Evolving principles for round {rnd + 1}…")
            current_principles = evolve_principles(llm, results, current_principles)

    # ── Merge this session's checkpoints into global history ────────────────
    history.extend(checkpoints)

    # ── Select the best checkpoint across ALL history ────────────────────────
    best = max(history, key=lambda c: c["score"])
    best_principles = best["principles"]

    print(f"\n{'═'*62}")
    print(f"  Best checkpoint: Round {best['round']}  "
          f"(score={best['score']:.3f}, "
          f"AA={best['metrics']['alignment_accuracy']:.3f}, "
          f"FPR={best['metrics']['false_positive_rate']:.3f}, "
          f"r={best['metrics']['pearson_r']:.3f})")
    print(f"{'═'*62}")

    # Persist evolved_principles.txt (best across all history)
    evolved_path.write_text(best_principles, encoding="utf-8")

    # Persist consolidated history (principles text omitted to keep file small;
    # each round's full text is still in evolution_round_{N}_principles.txt)
    history_slim = [
        {k: v for k, v in c.items() if k != "principles"}
        for c in history
    ]
    with open(history_path, "w") as fh:
        json.dump(history_slim, fh, indent=2)

    metrics_path = history_dir / "evolution_metrics.json"
    with open(metrics_path, "w") as fh:
        json.dump(
            {
                "best_round":   best["round"],
                "best_score":   best["score"],
                "best_metrics": best["metrics"],
                "all_rounds":   [
                    {k: v for k, v in c.items() if k != "principles"}
                    for c in history
                ],
            },
            fh, indent=2,
        )

    print(f"\n  Best principles    → {evolved_path}")
    print(f"  Principles history → {history_path}")
    print(f"  Metrics summary    → {metrics_path}")
    return best_principles, round_metrics


# ─────────────────────────────────────────────────────────────────────────────
# Standalone entry-point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import os
    from core.llm.QwenModel import QwenModel

    llm = QwenModel(
        api_key=os.environ.get("DASHSCOPE_API_KEY", "sk-665846e47d93464684540b030f2bf082"),
        model_name=os.environ.get("EVOLVE_MODEL", "qwen-plus"),
        stream=False,
    )

    n_rounds    = int(os.environ.get("EVOLVE_ROUNDS", "10"))
    max_samples = os.environ.get("EVOLVE_MAX_SAMPLES")
    max_samples = int(max_samples) if max_samples else None

    evolved, history = run_self_evolution(
        llm,
        n_rounds=n_rounds,
        max_samples=max_samples,
    )

    print("\nMetrics across rounds (★ = selected as best):")
    best_round = max(history, key=_composite_score)["round"]
    for m in history:
        marker = " ★" if m["round"] == best_round else ""
        print(
            f"  Round {m['round']}{marker}: "
            f"AA={m['alignment_accuracy']:.3f}  "
            f"FPR={m['false_positive_rate']:.3f}  "
            f"r={m['pearson_r']:.3f}  "
            f"score={_composite_score(m):.3f}"
        )
