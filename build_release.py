import json, os
from data import build_messages

OUT = "release/dataset/data"
pages = {}
for split, name in [("train", "train"), ("val", "validation"), ("test", "test")]:
    os.makedirs(f"{OUT}/extraction", exist_ok=True)
    with open(f"{OUT}/extraction/{name}.jsonl", "w") as f:
        for r in map(json.loads, open(f"data/{split}.jsonl")):
            p = build_messages(r)[0]["content"]
            pages[r["id"]] = p
            f.write(json.dumps({"id": r["id"], "vertical": r["vertical"], "site": r["site"], "schema": r["schema"], "context": r["context"], "gold": r["gold"], "prompt": p}) + "\n")
os.makedirs(f"{OUT}/sft", exist_ok=True)
with open(f"{OUT}/sft/train.jsonl", "w") as f:
    for r in map(json.loads, open("data/sft_rs_v3.jsonl")):
        f.write(json.dumps({"id": r["id"], "vertical": r["vertical"], "prompt": pages[r["id"]], "completion": r["text"], "reward": r["reward"]}) + "\n")
os.makedirs(f"{OUT}/dpo", exist_ok=True)
with open(f"{OUT}/dpo/train.jsonl", "w") as f:
    for r in map(json.loads, open("data/dpo_pairs.jsonl")):
        f.write(json.dumps({"id": r["id"], "vertical": r["vertical"], "prompt": pages[r["id"]], "chosen": r["chosen"], "rejected": r["rejected"], "reward_chosen": r["r_chosen"], "reward_rejected": r["r_rejected"]}) + "\n")
