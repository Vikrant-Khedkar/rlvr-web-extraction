import argparse, json, os, sys

from data import build_messages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--n", type=int, default=None)
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    out = f"{a.output_dir or cfg['output_dir']}_s{a.seed}"
    model = a.model or cfg["model"]

    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer
    from trl import DPOConfig, DPOTrainer

    tok = AutoTokenizer.from_pretrained(model)
    end = cfg.get("end_token", "<|im_end|>")
    if end not in tok.get_vocab():
        sys.exit(f"end token {end!r} not in vocab")
    pages = {r["id"]: r for r in map(json.loads, open(cfg["train_file"]))}
    data, dropped = [], 0
    for p in [json.loads(l) for l in open(cfg["pairs_file"])][: a.n]:
        prompt = tok.apply_chat_template(build_messages(pages[p["id"]]), tokenize=False, add_generation_prompt=True, enable_thinking=False)
        if len(tok(prompt, add_special_tokens=False).input_ids) > cfg["max_prompt_tokens"]:
            dropped += 1
            continue
        data.append({"prompt": prompt, "chosen": p["chosen"] + end, "rejected": p["rejected"] + end})
    print(f"DPO pairs {len(data)} dropped_long {dropped}", flush=True)

    d = cfg["dpo"]
    if a.max_steps:
        d["max_steps"] = a.max_steps
    targs = DPOConfig(output_dir=out, seed=a.seed, report_to="none", logging_steps=1, bf16=cfg.get("bf16", True),
                      gradient_checkpointing=cfg.get("grad_ckpt", True), max_length=cfg["max_prompt_tokens"] + cfg["max_completion"],
                      truncation_mode="keep_start", **d)
    lora = LoraConfig(r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], target_modules="all-linear", task_type="CAUSAL_LM")
    tr = DPOTrainer(model=model, args=targs, train_dataset=Dataset.from_list(data), processing_class=tok, peft_config=lora)
    tr.train()
    tr.save_model(os.path.join(out, "final_adapter"))
    logs = [l for l in tr.state.log_history if "loss" in l]
    json.dump({"pairs": len(data), "dropped_long": dropped, "steps": tr.state.global_step, "first": logs[0] if logs else None, "last": logs[-1] if logs else None},
              open(os.path.join(out, "summary.json"), "w"))


if __name__ == "__main__":
    main()
