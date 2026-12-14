"""Voice alerts: short spoken versions of the warnings, read aloud by the browser's built-in voice (Web Speech API,
works offline in Chrome / Edge on Windows). Optional add-on: delete this file and its block in app.py to remove it.
Each spoken line is checked against the alert it came from: it may only use numbers that are in that alert,
so the voice can never say something the checked text does not (same idea as the chain-of-thought checkers).
"""
import html as _html
import json
import re

MAX_WORDS = 22


def _nums(s):
    return re.findall(r"\d+(?:\.\d+)?", s)


def say(kind, src):
    """Short spoken line for one alert dict / chain (kind decides the template). Returns text."""
    if kind == "warning":                                    # driver_warnings() row
        gap = f"{src['gap_m']:.0f}"
        act = src["action"].split(";")[0].replace(" should get into the pull-out", " pull into the pull-out").rstrip(". ")
        return f"Vehicle coming, {gap} metres ahead. {act}."
    if kind == "alert":                                      # alerts() row
        k = src.get("kind", "")
        if k == "collision":
            km = _nums(src["headline"])
            return "Collision ahead" + (f" at kilometre {km[0]}" if km else "") + ". Do not move until the road is cleared."
        if k == "diversion":
            return "Long jam ahead. Do not enter this ghat. Take the other route."
        if k in ("deadlock", "deadlock_warning"):
            return "Vehicles stuck face to face ahead. Hold your position. Do not reverse blindly."
        return "Caution. " + src["action"].split(".")[0] + "."
    if kind == "speed":                                      # conditions_table() row
        what = "Blind bend" if src["surface"] in ("asphalt", "concrete", "paved road") else src["surface"].capitalize()
        return (f"{what} ahead at kilometre {src['km'].split('-')[0]}. "
                f"Slow down to {src['safe_kmh']} kilometres per hour.")
    if kind == "hold":                                       # prevent.hold_chain() last step
        if "entrance" in src["text"]:
            return "Please wait at the entrance. Oncoming traffic is on the one-lane road."
        m = re.search(r"pull-out #(\d+)", src["text"])
        return f"One-lane stretch ahead with oncoming traffic. Wait in pull-out {m.group(1) if m else ''} now.".replace("  ", " ")
    if kind == "route":                                      # route_log row
        return f"Long wait ahead. The other route is about {(src['ghat_s'] - src['other_s']) / 60:.0f} minutes faster. Take it."
    if kind == "amb":                                        # prevent.amb_chain() steps joined
        t = src["text"]
        m = re.search(r"(\d+) m (behind|away)", t)
        if "coming towards" in t and m:
            return f"Ambulance coming towards you, {m.group(1)} metres away. Pull into the pull-out ahead and wait."
        if "behind" in t and m:
            return f"Ambulance behind you, {m.group(1)} metres. Pull into the next pull-out and let it pass."
        if "front of the queue" in t:
            return "Ambulance moving to the front. Please let it go first."
        return "Ambulance coming. Please wait at the entrance."
    if kind == "fuel":
        return src["text"].split(".")[0] + "."
    raise ValueError(kind)


def check_line(line, source_text):
    """(ok, problems): short enough, and every number spoken is in the source alert (minutes may be derived)."""
    probs = []
    if len(line.split()) > MAX_WORDS:
        probs.append(f"too long ({len(line.split())} words)")
    have = set(_nums(source_text))
    for n in _nums(line):
        if n not in have:
            probs.append(f"spoken number {n} is not in the alert")
    return not probs, probs


def lines_from(warnings=(), alerts=(), speed_rows=None, holds=(), routes=(), max_n=12, amb=()):
    """[(t, text, source_text, ok)] in time order: driver warnings, alerts, look-ahead holds, route advice, speed advice."""
    out = []
    for w in warnings:
        s = say("warning", w)
        out.append((w["t"], s, f"{w['message']} {w['action']}"))
    for a in alerts:
        if a.get("kind") in ("collision", "diversion", "deadlock", "deadlock_warning"):
            out.append((a["t"], say("alert", a), f"{a['headline']} {a['action']}"))
    for t, txt in holds:
        out.append((t, say("hold", {"text": txt}), txt))
    for t, txt in amb:
        out.append((t, say("amb", {"text": txt}), txt))
    for r, txt in routes:
        out.append((r["t"], say("route", r), txt + f" {(r['ghat_s'] - r['other_s']) / 60:.0f}"))
    out.sort(key=lambda x: x[0])
    out = out[:max_n] if max_n else out
    sp = []
    if speed_rows is not None and len(speed_rows):           # up to 3 slowest stretches, once each
        seen = set()
        for r in speed_rows.sort_values("safe_kmh").itertuples():
            d = r._asdict()
            line = say("speed", d)
            if r.safe_kmh < 30 and line not in seen and len(sp) < 3:
                seen.add(line)
                sp.append((0.0, line, " ".join(d["steps"])))
    res = []
    for t, s, src in sp + out:
        ok, _ = check_line(s, src)
        res.append((t, s, src, ok))
    return res


def html(lines, lang="en-IN", rate=1.0, height=260):
    """Small player: one button per line + 'speak all'. Speech starts only on a click (browsers require it)."""
    items = [dict(t=t, s=s) for t, s, _, ok in lines if ok]
    rows = "".join(f'<div class="r"><button data-i="{i}">🔊</button><span class="t">{int(x["t"]) // 60}:{int(x["t"]) % 60:02d}'
                   f'</span> {_html.escape(x["s"])}</div>' for i, x in enumerate(items))
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
body{{font-family:Inter,system-ui,sans-serif;margin:0;font-size:14px;color:#222}}
.bar{{display:flex;gap:10px;align-items:center;margin-bottom:8px}} button{{cursor:pointer;border:1px solid #bbb;background:#fff;border-radius:6px;padding:3px 8px}}
.r{{padding:4px 0;border-bottom:1px solid #eee}} .t{{color:#777;font-variant-numeric:tabular-nums;margin:0 6px}} #st{{color:#777}}
</style></head><body><div class="bar"><button id="all">🔊 Speak all</button><button id="stop">⏹ Stop</button><span id="st"></span></div>
{rows or '<i>No voice alerts for this run.</i>'}
<script>
const L={json.dumps([x["s"] for x in items])}, LANG={json.dumps(lang)}, RATE={float(rate)};
const st=document.getElementById('st');
function voice(){{const vs=speechSynthesis.getVoices();return vs.find(v=>v.lang===LANG)||vs.find(v=>v.lang.startsWith(LANG.slice(0,2)))||null;}}
function speak(t){{if(!('speechSynthesis' in window)){{st.textContent='This browser has no speech voice.';return;}}
  const u=new SpeechSynthesisUtterance(t);const v=voice();if(v)u.voice=v;u.lang=LANG;u.rate=RATE;speechSynthesis.speak(u);
  st.textContent=v?('voice: '+v.name):'default voice';}}
document.querySelectorAll('button[data-i]').forEach(b=>b.onclick=()=>{{speechSynthesis.cancel();speak(L[+b.dataset.i]);}});
document.getElementById('all').onclick=()=>{{speechSynthesis.cancel();L.forEach(speak);}};
document.getElementById('stop').onclick=()=>speechSynthesis.cancel();
</script></body></html>"""
