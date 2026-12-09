import collections, json, sys

from grader import score

preds, train, out, min_gap, min_chosen = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), float(sys.argv[5])
pages = {r["id"]: r for r in map(json.loads, open(train))}
by = collections.defaultdict(list)
for p in map(json.loads, open(preds)):
    g = pages[p["id"]]
    by[p["id"]].append((score(p["text"], g["gold"], g["schema"])["reward"], p["text"]))
pairs, stats = [], collections.Counter()
for i, s in by.items():
    s.sort(key=lambda x: -x[0])
    (rc, c), (rr, r) = s[0], s[-1]
    stats["pages"] += 1
    stats["all_perfect"] += rr >= 1.0
    if rc >= min_chosen and rc - rr >= min_gap:
        pairs.append({"id": i, "vertical": pages[i]["vertical"], "chosen": c, "rejected": r, "r_chosen": rc, "r_rejected": rr})
with open(out, "w") as f:
    for p in pairs:
        f.write(json.dumps(p) + "\n")
stats["pairs"] = len(pairs)
print(dict(stats), dict(collections.Counter(p["vertical"] for p in pairs)))
