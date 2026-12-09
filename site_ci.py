import collections, glob, json, os, random, statistics as st, sys

arms = dict(a.split("=", 1) for a in sys.argv[1:])
site = lambda i: "/".join(i.split("/")[:2])


def per_site(pat):
    page = collections.defaultdict(list)
    for p in sorted(glob.glob(pat)):
        for r in map(json.loads, open(p)):
            page[r["id"]].append(r[os.environ.get("KEY", "reward")])
    d = collections.defaultdict(list)
    for i, v in page.items():
        d[site(i)].append(st.mean(v))
    return {s: st.mean(v) for s, v in d.items()}


S = {a: per_site(p) for a, p in arms.items()}
sites = sorted(next(iter(S.values())))
names = list(S)
for i, x in enumerate(names):
    for y in names[i + 1:]:
        rng = random.Random(0)
        d = sorted(st.mean(S[x][s] - S[y][s] for s in [rng.choice(sites) for _ in sites]) for _ in range(10000))
        pt = st.mean(S[x][s] - S[y][s] for s in sites)
        verdict = "tie" if d[249] <= 0 <= d[9749] else (x if pt > 0 else y) + " better"
        print(f"{x:>8} - {y:<8} {pt:+.3f}  [{d[249]:+.3f}, {d[9749]:+.3f}]  {verdict}")
