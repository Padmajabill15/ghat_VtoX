"""Experiment: does step-by-step AI reasoning (chain of thought) beat the simple rule v2? Every chain is CHECKED.

    python scripts/cot_experiment.py --backend ollama --model llama3.2:1b --n 100 --k 3
    python scripts/cot_experiment.py --backend ollama --n 0 --k 5          (all 1,659 meetings with a real choice; slow)
    python scripts/cot_experiment.py --backend noisy --n 200 --k 5         (stand-in model: tests the pipeline, NOT a result)

Uses data/datasets/meetings.csv: simulated meetings where the simulator replayed every action, so the cheapest action
(label) and the cost of each action are known. Policies compared on the SAME meetings:
  rule_v2        the simple rule (ghat/explain.decide)
  ai_first       the first chain's decision (single chain of thought), counted only if the chain passed the check
  ai_majority    self-consistency: majority over the k checked chains
  final          what the system would do: ai_majority if agreement >= --min-agree, else rule v2 ("unsure")
Regret = cost of the chosen action - cost of the best action (s of extra waiting, lower is better).
Progress is saved after every meeting (rows.csv), so a stopped run continues where it left off.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ghat.cot import chain_from_rule, cot_decide  # noqa: E402
from ghat.explain import ollama_llm  # noqa: E402


def noisy_llm(seed):
    """Stand-in model: a correct chain, but 25% of the time it names the wrong yielder and 15% it invents a number."""
    rng = np.random.default_rng(seed)
    state = {}

    def ask(prompt):
        row = state["row"]
        t = chain_from_rule(row)
        u = rng.random()
        if u < 0.25:
            act = t.rsplit("DECISION: ", 1)[1].strip()
            other = ("B" if act[0] == "A" else "A")
            t = t.replace(f"so {act[0]} gives way", f"so {other} gives way").rsplit("DECISION:", 1)[0] + f"DECISION: {other}_behind"
        elif u < 0.40:
            t = t.replace("The gap is", "The gap is about 999 m, so")
        return t
    return ask, state


def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    m = [rng.choice(x, len(x)).mean() for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["ollama", "rule", "noisy"], default="ollama")
    ap.add_argument("--model", default=None, help="Ollama model (default GHAT_LLM_MODEL or llama3.2:1b)")
    ap.add_argument("--style", choices=["open", "rules"], default="open", help="open = goals only; rules = road rules given")
    ap.add_argument("--n", type=int, default=100, help="meetings to test (0 = all with a real choice)")
    ap.add_argument("--k", type=int, default=3, help="chains per meeting (self-consistency)")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--min-agree", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    d = pd.read_csv(ROOT / "data" / "datasets" / "meetings.csv")
    d = d[d.n_actions >= 2].reset_index().rename(columns={"index": "meeting"})
    if a.n:
        d = d.sample(n=min(a.n, len(d)), random_state=a.seed)
    name = a.out or f"{a.backend}{'_' + a.model.replace(':', '-') if a.model else ''}_{a.style}_k{a.k}_n{len(d)}"
    out = ROOT / "outputs" / "cot" / name
    out.mkdir(parents=True, exist_ok=True)
    rows_f, chains_f = out / "rows.csv", out / "chains.jsonl"
    done = set(pd.read_csv(rows_f).meeting) if rows_f.exists() else set()

    state = {}
    if a.backend == "ollama":
        llm = ollama_llm(a.model, temperature=a.temperature, timeout=120)
    elif a.backend == "rule":
        def llm(_):
            return chain_from_rule(state["row"])
    else:
        llm, state = noisy_llm(a.seed)

    todo = [r for r in d.to_dict("records") if r["meeting"] not in done]
    print(f"{len(d)} meetings ({len(done)} already done), k={a.k}, backend={a.backend}, style={a.style} -> {out}")
    for i, r in enumerate(todo, 1):
        state["row"] = r
        res = cot_decide(r, llm, k=a.k, min_agree=a.min_agree, style=a.style)
        ch = res["chains"]
        if ch and ch[0]["problems"] and ch[0]["problems"][0].startswith("model not reachable"):
            sys.exit("Ollama is not reachable. Start it (ollama serve) and pull a model: ollama pull llama3.2:1b")
        valid = [c["action"] for c in ch if c["valid"]]
        maj = pd.Series(valid).mode().iloc[0] if valid else None
        row = dict(meeting=r["meeting"], road=r["road"], label=r["label"], label_cost=r["label_cost"],
                   rule_v2=res["rule_action"], ai_first=ch[0]["action"] if ch and ch[0]["valid"] else None,
                   first_raw=ch[0]["action"] if ch else None, first_valid=bool(ch and ch[0]["valid"]),
                   ai_majority=maj, final=res["action"], source=res["source"], agreement=res["agreement"],
                   n_valid=len(valid), k=len(ch), first_problem="; ".join(ch[0]["problems"])[:200] if ch else "",
                   **{f"cost_{x}": r[f"cost_{x}"] for x in ("A_ahead", "A_behind", "B_ahead", "B_behind")})
        pd.DataFrame([row]).to_csv(rows_f, mode="a", header=not rows_f.exists(), index=False)
        with open(chains_f, "a", encoding="utf-8") as f:
            f.write(json.dumps(dict(meeting=r["meeting"], chains=ch)) + "\n")
        if i % 10 == 0:
            print(f"  {i}/{len(todo)}")

    R = pd.read_csv(rows_f)
    lines = [f"# Chain-of-thought experiment: {name}", "",
             f"Backend **{a.backend}**" + (f" (model {a.model or 'llama3.2:1b'})" if a.backend == "ollama" else
                                           " -- a STAND-IN, not an AI model: this tests the pipeline, it is not a result"),
             f", prompt style **{a.style}**, k = {a.k} chains per meeting, temperature {a.temperature}, unsure if agreement < {a.min_agree}.",
             f"{len(R)} simulated meetings with a real choice (data/datasets/meetings.csv). Simulated, assumed parameters.", "",
             "| Policy | decided by AI | accuracy (= simulator's best) | mean regret (s) | 95% interval | vs rule v2 (s) |",
             "|---|---|---|---|---|---|"]
    def cost(col):
        return np.array([r[f"cost_{x}"] if isinstance(x, str) else np.nan for x, (_, r) in zip(R[col], R.iterrows())], float)
    base = cost("rule_v2") - R.label_cost.to_numpy(float)
    for col, nm in (("rule_v2", "rule v2"), ("ai_first", "AI, single chain"), ("ai_majority", "AI, self-consistency (majority)"),
                    ("final", "system: AI if sure, else rule")):
        reg = cost(col) - R.label_cost.to_numpy(float)
        have = np.isfinite(reg)
        acc = (R[col] == R.label)[have].mean() if have.any() else np.nan
        lo, hi = boot_ci(reg)
        diff = np.nanmean(reg[have] - base[have]) if have.any() else np.nan
        share = "-" if col == "rule_v2" else f"{have.mean() * 100:.0f}%" if col != "final" else f"{(R.source == 'ai').mean() * 100:.0f}%"
        lines.append(f"| {nm} | {share} | {acc * 100:.1f}% | {np.nanmean(reg):.0f} | {lo:.0f} to {hi:.0f} | {diff:+.0f} |")
    right_bad = ((R.first_raw == R.label) & ~R.first_valid).mean()
    lines += ["", "**How good is the reasoning itself?**", "",
              f"- First chain passed the check: {R.first_valid.mean() * 100:.1f}%",
              f"- Right answer but reasoning rejected (invented numbers, wrong conclusion...): {right_bad * 100:.1f}% of meetings",
              f"- Mean agreement between the {a.k} chains: {R.agreement.mean() * 100:.0f}%",
              "- Where the system fell back to rule v2: " + ", ".join(f"{k}: {v}" for k, v in R.source.value_counts().items()),
              "", "Most common reasons a chain was rejected:", ""]
    probs = R.first_problem.fillna("").str.split("; ").explode()
    probs = probs[probs != ""].str.replace(r"\d+(\.\d+)?", "#", regex=True).value_counts().head(6)
    lines += [f"- {k} ({v})" for k, v in probs.items()] or ["- none"]
    lines += ["", "AI 'accuracy' counts only meetings where that policy produced a checked answer; regret is in simulated seconds."]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
