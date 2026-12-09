import collections, glob, json, re, sys


def strict(text, schema):
    t = re.sub(r"^```(?:json)?|```$", "", text.strip()).strip()
    try:
        v = json.loads(t)
    except Exception:
        return 0, len(schema)
    if not isinstance(v, dict):
        return 0, len(schema)
    ok = sum(isinstance(v.get(k), list) and all(isinstance(x, str) for x in v[k]) for k in schema)
    return ok, len(schema)


val = {r["id"]: r for r in map(json.loads, open("data/val.jsonl"))}
for name, pat in [(a.split("=")[0], a.split("=")[1]) for a in sys.argv[1:]]:
    ok = tot = 0
    by = collections.Counter()
    for path in sorted(glob.glob(pat)):
        for r in map(json.loads, open(path)):
            o, n = strict(r["text"], val[r["id"]]["schema"])
            ok += o
            tot += n
            by[r["vertical"]] += n - o
    print(f"{name:10s} strict-format fields {ok/tot:.3f}  violations by vertical {dict(by.most_common(3))}")
