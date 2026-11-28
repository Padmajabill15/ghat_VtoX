"""Yield rules read from priority.yaml. Every rule is UNVERIFIED vs IRC:SP:48."""
from pathlib import Path

import yaml

DEFAULT_FILE = Path(__file__).resolve().parent.parent / "priority.yaml"
KNOWN = {"emergency_first", "smaller_convoy_yields", "uphill_priority", "nearer_to_pullout_yields",
         "keep_left", "hold_at_entry"}


def load_rules(path=None):
    cfg = yaml.safe_load(Path(path or DEFAULT_FILE).read_text(encoding="utf-8"))
    rules = cfg["rules"]
    unknown = set(rules) - KNOWN
    if unknown:
        raise ValueError(f"unknown rules {unknown}")
    for name, r in rules.items():
        if r.get("status") != "unverified vs IRC:SP:48":
            raise ValueError(f"rule {name} must be marked 'unverified vs IRC:SP:48'")
    return cfg


class Priority:
    def __init__(self, cfg):
        self.rules = cfg["rules"]
        self.order = [n for n in cfg["order"] if self.on(n)]

    def on(self, name):
        return bool(self.rules.get(name, {}).get("enabled", False))

    @staticmethod
    def convoy(sim, v, gap_m):
        """Vehicles (not two-wheelers) queued close behind v, following the chain back."""
        n, front = 0, v
        behind = sorted((w for w in sim.lane() if w.dir == v.dir and w is not v and w.vtype != "two_wheeler"
                         and (v.pos - w.pos) * v.dir > 0), key=lambda w: (v.pos - w.pos) * v.dir)
        for w in behind:
            if (sim.rear(front) - w.pos) * v.dir > gap_m:
                break
            n, front = n + 1, w
        return n

    def choose(self, sim, a, b):
        """Return (yielder, pull-out, reverse?) or None. Ranks every feasible option by the rules in order."""
        opts = {v.vid: sim.options(v, o) for v, o in ((a, b), (b, a))}
        has_fwd = {k: any(not rev for _, _, rev in o) for k, o in opts.items()}
        only_rev = {k: bool(o) and not has_fwd[k] for k, o in opts.items()}
        cands = []
        for y, o in ((a, b), (b, a)):
            for cost, po, rev in opts[y.vid]:
                key = []
                for name in self.order:
                    if name == "emergency_first":
                        key.append(int(y.vtype == "ambulance" and o.vtype != "ambulance"))
                    elif name == "smaller_convoy_yields":
                        gap = self.rules[name].get("convoy_gap_m", 40)
                        key.append(self.convoy(sim, y, gap) - self.convoy(sim, o, gap))
                    elif name == "uphill_priority":
                        uphill = y.dir == sim.up_dir
                        exception = uphill and not rev and only_rev[o.vid]   # downhill past its last pull-out
                        key.append(int(uphill and not exception))
                    elif name == "keep_left":
                        key.append(int(not po["end"] and po.get("left_of", y.dir) != y.dir))   # 1 = pull-out on its right
                    elif name == "nearer_to_pullout_yields":
                        key.append(cost)
                key += [cost, y.vid]
                cands.append((tuple(key), y, po, rev))
        if not cands:
            return None
        _, y, po, rev = min(cands, key=lambda c: c[0])
        return y, po, rev
