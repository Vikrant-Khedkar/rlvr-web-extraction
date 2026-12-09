import argparse, collections, json, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import build_messages
from grader import score


def load(path, n):
    rows = [json.loads(l) for l in open(path)]
    return rows[:n] if n else rows


def summarize(rows, scored):
    by_v = collections.defaultdict(list)
    for r, s in zip(rows, scored):
        by_v[r["vertical"]].append(s)
    agg = lambda ss: {
        "n": len(ss),
        "reward": round(sum(s["reward"] for s in ss) / len(ss), 4),
        "exact": round(sum(s["exact"] for s in ss) / len(ss), 4),
        "parse_fail": round(sum(s["status"] in ("invalid_json", "not_object", "unclosed_think") for s in ss) / len(ss), 4),
        "extra_keys": round(sum(s["status"] == "extra_keys" for s in ss) / len(ss), 4),
    }
    return {"all": agg(scored), "by_vertical": {v: agg(ss) for v, ss in sorted(by_v.items())}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--modes", nargs="+", default=["no_think", "think"])
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens-no-think", type=int, default=512)
    ap.add_argument("--max-tokens-think", type=int, default=4096)
    ap.add_argument("--lora", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    rows = load(a.data, a.n)
    os.makedirs(a.out, exist_ok=True)
    think_needed = "think" in a.modes
    llm = LLM(model=a.model, max_model_len=8192 if think_needed else 4096, gpu_memory_utilization=0.9, seed=a.seed, enable_lora=bool(a.lora), max_lora_rank=64 if a.lora else 16)
    lora_req = None
    if a.lora:
        from vllm.lora.request import LoRARequest
        lora_req = LoRARequest("adapter", 1, a.lora)
    tag = a.model.split("/")[-1] + (f"+{os.path.basename(a.lora.rstrip('/'))}" if a.lora else "")
    results = {"model": a.model, "lora": a.lora, "data": a.data, "n": len(rows), "samples": a.samples, "temperature": a.temperature, "modes": {}}
    for mode in a.modes:
        think = mode == "think"
        sp = SamplingParams(temperature=a.temperature, n=a.samples, max_tokens=a.max_tokens_think if think else a.max_tokens_no_think, seed=a.seed)
        t0 = time.time()
        outs = llm.chat([build_messages(r) for r in rows], sp, chat_template_kwargs={"enable_thinking": think}, use_tqdm=False, lora_request=lora_req)
        dt = time.time() - t0
        flat_rows, scored, ntok, trunc = [], [], 0, 0
        with open(os.path.join(a.out, f"preds_{tag}_{mode}.jsonl"), "w") as f:
            for r, o in zip(rows, outs):
                for j, c in enumerate(o.outputs):
                    s = score(c.text, r["gold"], r["schema"])
                    ntok += len(c.token_ids)
                    trunc += c.finish_reason == "length"
                    flat_rows.append(r)
                    scored.append(s)
                    f.write(json.dumps({"id": r["id"], "sample": j, "vertical": r["vertical"], "site": r["site"], "reward": s["reward"], "exact": s["exact"], "status": s["status"], "fields": s["fields"], "format_ok": s.get("format_ok"), "text": c.text, "gold": r["gold"]}) + "\n")
        m = summarize(flat_rows, scored)
        m["format_ok"] = round(sum(x.get("format_ok", 0.0) for x in scored) / len(scored), 4)
        m.update({"gen_s": round(dt, 1), "mean_out_tokens": round(ntok / len(scored), 1), "truncated": round(trunc / len(scored), 4), "out_tok_per_s": round(ntok / dt, 1)})
        if a.samples > 1:
            groups = [scored[i:i + a.samples] for i in range(0, len(scored), a.samples)]
            m["group_reward_std_mean"] = round(sum((sum((x["reward"] - sum(y["reward"] for y in g) / len(g)) ** 2 for x in g) / len(g)) ** 0.5 for g in groups) / len(groups), 4)
            m["groups_zero_variance"] = round(sum(len({round(x["reward"], 6) for x in g}) == 1 for g in groups) / len(groups), 4)
            m["best_of_n_reward"] = round(sum(max(x["reward"] for x in g) for g in groups) / len(groups), 4)
        results["modes"][mode] = m
        print(f"METRIC {tag} {mode} " + json.dumps(m["all"]) + f" out_tok={m['mean_out_tokens']} trunc={m['truncated']}", flush=True)
    with open(os.path.join(a.out, f"metrics_{tag}.json"), "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
