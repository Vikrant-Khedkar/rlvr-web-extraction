import argparse, json, math, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import build_messages
import grader
from grader import score
from setup_check import unpatch_vllm_compile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--init-adapter", default=None)
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    if a.output_dir:
        cfg["output_dir"] = a.output_dir
    if a.max_steps:
        cfg["grpo"]["max_steps"] = a.max_steps
    if a.seed is not None:
        cfg["grpo"]["seed"] = a.seed
        cfg["output_dir"] = f"{cfg['output_dir']}_s{a.seed}"
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    out = cfg["output_dir"]
    os.makedirs(out, exist_ok=True)
    grader.STRICT = bool(cfg.get("grader_strict", False))
    if a.init_adapter:
        merged = os.path.join(out, "init_merged")
        if not os.path.exists(os.path.join(merged, "config.json")):
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer
            base = AutoModelForCausalLM.from_pretrained(cfg["model"], torch_dtype=torch.bfloat16)
            PeftModel.from_pretrained(base, a.init_adapter).merge_and_unload().save_pretrained(merged)
            AutoTokenizer.from_pretrained(cfg["model"]).save_pretrained(merged)
        cfg["model"] = merged
    rows = [json.loads(l) for l in open(cfg["train_file"])]
    if cfg.get("n_train"):
        rows = rows[: cfg["n_train"]]
    k = cfg.get("oversample_empty", 1)
    if k > 1:
        rows += [r for r in rows if any(not v for v in r["gold"].values())] * (k - 1)
    ds = Dataset.from_list([{"prompt": build_messages(r), "gold": json.dumps(r["gold"]), "schema": json.dumps(r["schema"]), "id": r["id"]} for r in rows])
    comp_log = open(os.path.join(out, "completions.jsonl"), "a")
    state = {"step": 0}

    def reward(completions, gold, schema, id, **_):
        rs = []
        for c, g, s, i in zip(completions, gold, schema, id):
            text = c[-1]["content"] if isinstance(c, list) else c
            r = score(text, json.loads(g), json.loads(s))
            rs.append(r["reward"])
            comp_log.write(json.dumps({"step": state["step"], "id": i, "reward": r["reward"], "status": r["status"], "fields": r["fields"], "text": text}) + "\n")
        comp_log.flush()
        return rs

    stop_reason = {}

    class Guard(TrainerCallback):
        def on_step_begin(self, args, st, control, **kw):
            state["step"] = st.global_step

        def on_log(self, args, st, control, logs=None, **kw):
            logs = logs or {}
            with open(os.path.join(out, "metrics.jsonl"), "a") as f:
                f.write(json.dumps({"step": st.global_step, "time": time.time(), **logs}) + "\n")
            loss = logs.get("loss")
            if loss is not None and not math.isfinite(loss):
                stop_reason["why"] = f"non-finite loss at step {st.global_step}"
            if logs.get("completions/mean_length", 99) < cfg.get("kill_min_mean_length", 8):
                stop_reason["why"] = f"completion length collapsed to {logs['completions/mean_length']}"
            if logs.get("completions/clipped_ratio", 0) > cfg.get("kill_max_clipped_ratio", 0.5):
                stop_reason["why"] = f"clipped ratio {logs['completions/clipped_ratio']}"
            if stop_reason:
                control.should_training_stop = True

    gkeys = {k: v for k, v in cfg["grpo"].items()}
    targs = GRPOConfig(output_dir=out, report_to="none", logging_steps=1, bf16=cfg.get("bf16", True), gradient_checkpointing=cfg.get("grad_ckpt", True), **gkeys)
    lora = LoraConfig(r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=0.0, target_modules="all-linear", task_type="CAUSAL_LM")
    trainer = GRPOTrainer(model=cfg["model"], reward_funcs=reward, args=targs, train_dataset=ds, peft_config=lora, callbacks=[Guard()])
    patched = unpatch_vllm_compile(trainer.model)
    print(json.dumps({"vllm_patched_modules": patched, "n_train": len(ds)}), flush=True)
    resume = a.resume and any(d.startswith("checkpoint-") for d in os.listdir(out))
    t0 = time.time()
    trainer.train(resume_from_checkpoint=True if resume else None)
    trainer.save_model(os.path.join(out, "final_adapter"))
    summary = {"stop_reason": stop_reason.get("why"), "train_s": round(time.time() - t0, 1), "global_step": trainer.state.global_step, "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"))
    print("TRAIN_SUMMARY " + json.dumps(summary), flush=True)
    sys.exit(2 if stop_reason else 0)


if __name__ == "__main__":
    main()
