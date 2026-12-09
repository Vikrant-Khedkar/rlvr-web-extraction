import collections, glob, json, statistics as st, sys
from grader import score

test = {r["id"]: r for r in map(json.loads, open("data/test.jsonl"))}
groups = collections.OrderedDict()
for d in sorted(glob.glob("results/test/*")):
    n = d.split("/")[-1]
    groups.setdefault(n.rsplit("_s", 1)[0] if "_s" in n else n, []).append(d)
for arm, dirs in groups.items():
    per = []
    for d in dirs:
        P = [json.loads(l) for l in open(glob.glob(f"{d}/preds*.jsonl")[0])]
        lax = [score(p["text"], test[p["id"]]["gold"], test[p["id"]]["schema"], strict=False) for p in P]
        strict = [score(p["text"], test[p["id"]]["gold"], test[p["id"]]["schema"], strict=True) for p in P]
        per.append((len(P), st.mean(s["reward"] for s in lax), st.mean(s["reward"] for s in strict), st.mean(s["format_ok"] for s in lax)))
        with open(f"{d}/scored.jsonl", "w") as f:
            for p, a, b in zip(P, lax, strict):
                f.write(json.dumps({"id": p["id"], "reward": a["reward"], "strict": b["reward"], "format_ok": a["format_ok"]}) + "\n")
    fmt = lambda i: " / ".join(f"{x[i]:.3f}" for x in per)
    print(f"{arm:10} n={per[0][0]}  lenient {fmt(1)} (mean {st.mean(x[1] for x in per):.3f})  strict {fmt(2)} (mean {st.mean(x[2] for x in per):.3f})  format {fmt(3)}")
