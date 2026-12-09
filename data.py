import argparse, collections, json, os, random

VERTICALS = ["auto", "book", "camera", "job", "movie", "nbaplayer", "restaurant", "university"]

PROMPT = (
    "Extract the following fields from the web page text below.\n"
    "Fields: {fields}\n\n"
    "Return only a JSON object with exactly these keys. Each value is a list of strings copied exactly as they appear in the page. "
    "Use an empty list when a field is not on the page.\n\n"
    "PAGE ({vertical}):\n{context}"
)


def build_messages(ex):
    return [{"role": "user", "content": PROMPT.format(fields=", ".join(ex["schema"]), vertical=ex["vertical"], context=ex["context"])}]


def visible_gold(fields, context):
    out, misaligned = {}, 0
    for k, values in fields.items():
        keep = []
        for mentions in values:
            vis = [m for m in mentions if m[0] < len(context)]
            if not vis:
                continue
            off, val = vis[0]
            if context[off:off + len(val)] != val and val not in context:
                misaligned += 1
                continue
            keep.append(val)
        out[k] = list(dict.fromkeys(keep))
    return out, misaligned


def convert(split_rows, vertical, schema):
    rows, stats = [], collections.Counter()
    for r in split_rows:
        meta = json.loads(r["metadata"])
        gold, mis = visible_gold(json.loads(r["fields"]), r["context"])
        stats["misaligned"] += mis
        stats["pages"] += 1
        for k in schema:
            raw = json.loads(r["fields"]).get(k, [])
            if raw and not gold.get(k):
                stats["hidden_by_truncation"] += 1
            if not gold.get(k):
                stats["empty_fields"] += 1
        rows.append({"id": r["id"], "vertical": vertical, "site": meta["site"], "schema": schema, "context": r["context"], "gold": {k: gold.get(k, []) for k in schema}})
    return rows, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--train-per-vertical", type=int, default=500)
    ap.add_argument("--val-per-vertical", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from datasets import load_dataset
    rng = random.Random(a.seed)
    os.makedirs(a.out, exist_ok=True)
    report, splits = {}, {"train": [], "val": [], "test": []}
    site_sets = collections.defaultdict(dict)
    for v in VERTICALS:
        d = load_dataset("tasksource/swde", v)
        schema = sorted(json.loads(d["train"][0]["fields"]).keys())
        for src, dst in [("train", "train"), ("validation", "val"), ("test", "test")]:
            rows, st = convert(d[src], v, schema)
            site_sets[v][dst] = sorted({r["site"] for r in rows})
            if dst == "train":
                rows = rng.sample(rows, min(a.train_per_vertical, len(rows)))
            elif dst == "val":
                rows = rng.sample(rows, min(a.val_per_vertical, len(rows)))
            splits[dst] += rows
            report[f"{v}/{dst}"] = dict(st)
    for v in VERTICALS:
        s = site_sets[v]
        assert not set(s["train"]) & set(s["test"]), f"site leak train/test in {v}"
        report[f"{v}/sites"] = s
    for k, rows in splits.items():
        rng.shuffle(rows)
        with open(os.path.join(a.out, f"{k}.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        report[f"n_{k}"] = len(rows)
    with open(os.path.join(a.out, "report.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps({k: v for k, v in report.items() if k.startswith("n_")}))


if __name__ == "__main__":
    main()
