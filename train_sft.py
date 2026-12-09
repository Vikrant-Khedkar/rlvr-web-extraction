import argparse, json, os, random, sys

from data import build_messages


def load_rows(cfg):
    pages = {r["id"]: r for r in map(json.loads, open(cfg["train_file"]))}
    rows = [json.loads(l) for l in open(cfg["sft_file"])]
    cap = cfg.get("per_vertical_cap")
    if cap:
        random.Random(0).shuffle(rows)
        seen = {}
        rows = [r for r in rows if seen.setdefault(r["vertical"], 0) < cap and not seen.__setitem__(r["vertical"], seen[r["vertical"]] + 1)]
    return [(pages[r["id"]], r["text"]) for r in rows]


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
    from trl import SFTConfig, SFTTrainer

    tok = AutoTokenizer.from_pretrained(model)
    end = cfg.get("end_token", "<|im_end|>")
    if end not in tok.get_vocab():
        sys.exit(f"end token {end!r} not in vocab")
    data, dropped = [], 0
    for page, text in load_rows(cfg)[: a.n]:
        prompt = tok.apply_chat_template(build_messages(page), tokenize=False, add_generation_prompt=True, enable_thinking=False)
        if len(tok(prompt, add_special_tokens=False).input_ids) > cfg["max_prompt_tokens"]:
            dropped += 1
            continue
        data.append({"prompt": prompt, "completion": text + end})
    print(f"SFT rows {len(data)} dropped_long {dropped}", flush=True)

    s = cfg["sft"]
    if a.max_steps:
        s["max_steps"] = a.max_steps
    targs = SFTConfig(output_dir=out, seed=a.seed, report_to="none", logging_steps=1, bf16=cfg.get("bf16", True),
                      gradient_checkpointing=cfg.get("grad_ckpt", True), completion_only_loss=True,
                      max_length=cfg["max_prompt_tokens"] + cfg["max_completion"], **s)
    lora = LoraConfig(r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], target_modules="all-linear", task_type="CAUSAL_LM")
    tr = SFTTrainer(model=model, args=targs, train_dataset=Dataset.from_list(data), processing_class=tok, peft_config=lora)
    batch = tr.get_train_dataloader().__iter__().__next__()
    if (batch["labels"] != -100).sum() == 0:
        sys.exit("no supervised tokens: completion mask broken")
    tr.train()
    tr.save_model(os.path.join(out, "final_adapter"))
    json.dump({"rows": len(data), "dropped_long": dropped, "steps": tr.state.global_step,
               "final_loss": next((l["loss"] for l in reversed(tr.state.log_history) if "loss" in l), None)},
              open(os.path.join(out, "summary.json"), "w"))


if __name__ == "__main__":
    main()
