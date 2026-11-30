"""Does verify_pseudo.py really catch bugs? Plant one bug at a time and check that the matching check FAILS.

    python scripts/mutation_test_pseudo.py          (about 4 x 1.5 minutes)

Writes outputs/pseudo_verification/mutation_test.md. Nothing in ghat/ is changed on disk: bugs are patched in memory.
"""
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

MUTANTS = {
    "Diversion rule uses a tenth of the jam limit": "divert",
    "Single-message check accepts stale messages": "stale",
    "Step-by-step check ignores position jumps": "jump",
    "Chain checker accepts any reasoning text": "anychain",
}


def apply(which):
    import ghat.cot as cot
    import ghat.explain as ex
    import ghat.sim as sm
    if which == "divert":
        orig = sm.Sim._divert

        def bad(self):
            lim = self.p.jam_limit_m
            self.p.jam_limit_m = lim / 10 if lim else 0
            orig(self)
            self.p.jam_limit_m = lim
        sm.Sim._divert = bad
    elif which == "stale":
        ex.MAX_AGE_S = 1e9
    elif which == "jump":
        cot.SPEED_TOL_KMH = 1e9
    elif which == "anychain":
        cot.validate = lambda *a, **k: (True, [])


def main():
    if len(sys.argv) > 1:                         # child process: one mutant
        apply(sys.argv[1])
        v = importlib.import_module("verify_pseudo")
        v.OUT = ROOT / "outputs" / f"_mutant_{sys.argv[1]}"
        v.main()
        import pandas as pd
        c = pd.DataFrame(v.CHECKS)
        f = c[c.result == "FAIL"]
        print("FAILED:: " + " || ".join(f"{a}: {b} ({d})" for a, b, d in zip(f.feature, f.check, f.detail)))
        return
    import subprocess
    lines = ["# Mutation test: does the verifier catch planted bugs?", "", "| Planted bug | Checks that failed |", "|---|---|"]
    for name, key in MUTANTS.items():
        r = subprocess.run([sys.executable, __file__, key], capture_output=True, text=True, cwd=ROOT)
        got = next((l[9:] for l in r.stdout.splitlines() if l.startswith("FAILED:: ")), "") or "NONE (bug not caught!)"
        lines.append(f"| {name} | {got} |")
        print(name, "->", got[:150])
        import shutil
        shutil.rmtree(ROOT / "outputs" / f"_mutant_{key}", ignore_errors=True)
    out = ROOT / "outputs" / "pseudo_verification" / "mutation_test.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("->", out)


if __name__ == "__main__":
    main()
