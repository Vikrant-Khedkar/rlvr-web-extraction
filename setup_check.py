import argparse, gc, json, math, os, random, re, subprocess, sys, time

SCHEMA = ["name", "brand", "price"]
BRANDS = ["Acme", "Globex", "Initech", "Umbrella", "Hooli", "Stark", "Wayne", "Tyrell"]
ITEMS = ["Desk Lamp", "Trail Shoe", "Coffee Grinder", "Backpack", "Headphones", "Kettle", "Monitor Arm", "Yoga Mat"]


def toy_examples(n, seed=0):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        name, brand = ITEMS[i % len(ITEMS)], BRANDS[(i * 3) % len(BRANDS)]
        price = f"{rng.randint(5, 400)}.{rng.randint(0, 99):02d}"
        html = (
            f"<html><body><nav>Home &gt; Shop</nav><div class='p'><h1>{name}</h1>"
            f"<span class='by'>by {brand}</span><div class='cost'>${price}</div>"
            f"<p>Free shipping over $50. {rng.randint(10, 999)} reviews.</p></div></body></html>"
        )
        prompt = (
            f"Extract these fields from the page as a JSON object with keys {SCHEMA}. "
            f"price is a number string without currency. Reply with JSON only.\n\n{html}"
        )
        out.append({"prompt": [{"role": "user", "content": prompt}], "gold": {"name": name, "brand": brand, "price": price}})
    return out


def parse_json(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def norm(v):
    return re.sub(r"[\s$,]", "", str(v)).lower()


def field_acc(pred, gold):
    if pred is None:
        return 0.0
    return sum(norm(pred.get(k, "")) == norm(gold[k]) for k in SCHEMA) / len(SCHEMA)


def completion_text(c):
    return c[-1]["content"] if isinstance(c, list) else c


def reward_fields(completions, gold, **_):
    return [field_acc(parse_json(completion_text(c)), g) for c, g in zip(completions, gold)]


def gpu_info():
    import torch
    if not torch.cuda.is_available():
        return {"gpu": None}
    p = torch.cuda.get_device_properties(0)
    return {"gpu": p.name, "gpu_mem_gb": round(p.total_memory / 2**30, 1)}


def versions():
    out = {}
    for mod in ["torch", "transformers", "trl", "peft", "vllm"]:
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            out[mod] = None
    return out


def cmd_gen(a):
    exs = toy_examples(a.n)
    res = {"check": "gen", "model": a.model, "backend": a.backend, **versions(), **gpu_info(), "modes": {}}
    if a.backend == "vllm":
        from vllm import LLM, SamplingParams
        t0 = time.time()
        llm = LLM(model=a.model, max_model_len=4096, gpu_memory_utilization=0.85, seed=0)
        res["load_s"] = round(time.time() - t0, 1)
    else:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.model)
        model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32)
    for think in [False, True]:
        max_new = 2048 if think else 256
        t0 = time.time()
        if a.backend == "vllm":
            sp = SamplingParams(temperature=0.0, max_tokens=max_new)
            outs = llm.chat([e["prompt"] for e in exs], sp, chat_template_kwargs={"enable_thinking": think}, use_tqdm=False)
            texts = [o.outputs[0].text for o in outs]
            ntok = sum(len(o.outputs[0].token_ids) for o in outs)
            truncated = sum(o.outputs[0].finish_reason == "length" for o in outs)
        else:
            texts, ntok, truncated = [], 0, 0
            for e in exs:
                ids = tok.apply_chat_template(e["prompt"], add_generation_prompt=True, return_tensors="pt", enable_thinking=think, return_dict=True)
                gen = model.generate(**ids, max_new_tokens=min(max_new, 48), do_sample=False)[0][ids["input_ids"].shape[1]:]
                texts.append(tok.decode(gen, skip_special_tokens=True))
                ntok += len(gen)
                truncated += len(gen) >= min(max_new, 48)
        dt = time.time() - t0
        parsed = [parse_json(t) for t in texts]
        res["modes"]["think" if think else "no_think"] = {
            "json_parse_rate": sum(p is not None for p in parsed) / len(texts),
            "field_acc": round(sum(field_acc(p, e["gold"]) for p, e in zip(parsed, exs)) / len(exs), 3),
            "has_think_close": sum("</think>" in t for t in texts),
            "truncated": truncated,
            "mean_out_tokens": round(ntok / len(texts), 1),
            "tok_per_s": round(ntok / dt, 1),
            "sample": texts[0][-300:],
        }
    nt = res["modes"]["no_think"]
    res["pass"] = nt["json_parse_rate"] >= 0.5 if a.backend == "vllm" else len(texts) == len(exs)
    print("RESULT " + json.dumps(res))


def unpatch_vllm_compile(model):
    n = 0
    for m in model.modules():
        if hasattr(type(m), "do_not_compile") or "do_not_compile" in getattr(type(m).__call__, "__qualname__", "") or type(m).__call__.__module__.startswith("vllm"):
            m.__dict__["do_not_compile"] = True
            n += 1
    return n


def cmd_grpo(a):
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from trl import GRPOConfig, GRPOTrainer
    from transformers import TrainerCallback

    exs = toy_examples(a.n, seed=1)
    ds = Dataset.from_list([{"prompt": e["prompt"], "gold": e["gold"]} for e in exs])
    on_gpu = torch.cuda.is_available()
    ng = a.num_generations
    cfg = GRPOConfig(
        output_dir="/tmp/grpo_check",
        max_steps=a.steps,
        per_device_train_batch_size=ng,
        gradient_accumulation_steps=1,
        num_generations=ng,
        max_completion_length=a.max_completion,
        learning_rate=1e-5,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        bf16=on_gpu,
        gradient_checkpointing=on_gpu,
        use_vllm=a.vllm,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=0.35,
        vllm_max_model_length=2048,
        chat_template_kwargs={"enable_thinking": False},
        use_cpu=not on_gpu,
        seed=0,
    )
    lora = LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM")
    step_times, logs = [], []

    class Timer(TrainerCallback):
        def on_step_begin(self, *_, **__):
            self.t = time.time()

        def on_step_end(self, *_, **__):
            step_times.append(time.time() - self.t)

        def on_log(self, args, state, control, logs_=None, **kw):
            logs.append(kw.get("logs") or logs_ or {})

    trainer = GRPOTrainer(model=a.model, reward_funcs=reward_fields, args=cfg, train_dataset=ds, peft_config=lora, callbacks=[Timer()])
    patched = unpatch_vllm_compile(trainer.model)
    before = {n: p.detach().float().norm().item() for n, p in trainer.model.named_parameters() if "lora_B" in n}
    t0 = time.time()
    trainer.train()
    after = {n: p.detach().float().norm().item() for n, p in trainer.model.named_parameters() if "lora_B" in n}
    moved = sum(abs(after[n] - before[n]) > 0 for n in before)
    losses = [l["loss"] for l in logs if "loss" in l]
    rewards = [l.get("reward") for l in logs if "reward" in l]
    res = {
        "check": "grpo", "model": a.model, "use_vllm": a.vllm, **versions(), **gpu_info(),
        "steps": a.steps, "num_generations": ng, "max_completion": a.max_completion,
        "train_s": round(time.time() - t0, 1),
        "step_s": [round(s, 1) for s in step_times],
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1) if on_gpu else None,
        "losses": losses, "rewards": rewards,
        "lora_B_tensors": len(before), "lora_B_moved": moved, "vllm_patched_modules": patched,
        "sampling_metrics": {k: [l[k] for l in logs if k in l] for k in sorted({k for l in logs for k in l}) if any(s in k for s in ("sampling", "importance", "clip", "kl", "entropy"))},
    }
    logp_diff = [v for k, vs in res["sampling_metrics"].items() if "logp_difference/mean" in k for v in vs]
    res["max_logp_diff_mean"] = max(logp_diff) if logp_diff else None
    res["pass"] = (
        len(step_times) == a.steps and len(before) > 0 and moved > 0
        and all(math.isfinite(x) for x in losses) and len(rewards) > 0
        and (not a.vllm or (res["max_logp_diff_mean"] is not None and res["max_logp_diff_mean"] < 0.1))
    )
    print("RESULT " + json.dumps(res))


def run_sub(args, timeout):
    t0 = time.time()
    p = subprocess.run([sys.executable, os.path.abspath(__file__), *args], capture_output=True, text=True, timeout=timeout)
    lines = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
    if lines:
        res = json.loads(lines[-1][7:])
    else:
        res = {"check": args[0], "args": args, "pass": False, "returncode": p.returncode, "stderr_tail": p.stderr[-3000:]}
    res["wall_s"] = round(time.time() - t0, 1)
    print(json.dumps(res), flush=True)
    return res


def cmd_all(a):
    if a.install:
        t0 = time.time()
        pkgs = ["trl[vllm]", "peft"]
        try:
            subprocess.run(["uv", "pip", "install", "--system", "-q", *pkgs], check=True)
        except (FileNotFoundError, subprocess.CalledProcessError):
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)
        print(json.dumps({"install_s": round(time.time() - t0, 1)}), flush=True)
    backend = "hf" if a.smoke else "vllm"
    results = []
    for m in a.gen_models:
        results.append(run_sub(["gen", "--model", m, "--backend", backend, "--n", str(a.n)], a.timeout))
    for m in a.grpo_models:
        extra = ["--steps", "2", "--num-generations", "4", "--max-completion", "80"] if a.smoke else ["--vllm"]
        results.append(run_sub(["grpo", "--model", m, "--n", str(a.n), *extra], a.timeout))
    summary = {"all_pass": all(r.get("pass") for r in results), "checks": [(r.get("check"), r.get("model"), r.get("pass")) for r in results]}
    print("SUMMARY " + json.dumps(summary), flush=True)
    sys.exit(0 if summary["all_pass"] else 3)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--model", required=True)
    g.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    g.add_argument("--n", type=int, default=16)
    r = sub.add_parser("grpo")
    r.add_argument("--model", required=True)
    r.add_argument("--n", type=int, default=16)
    r.add_argument("--steps", type=int, default=3)
    r.add_argument("--num-generations", type=int, default=8)
    r.add_argument("--max-completion", type=int, default=256)
    r.add_argument("--vllm", action="store_true")
    al = sub.add_parser("all")
    al.add_argument("--smoke", action="store_true")
    al.add_argument("--install", action="store_true")
    al.add_argument("--n", type=int, default=16)
    al.add_argument("--timeout", type=int, default=1800)
    al.add_argument("--gen-models", nargs="*", default=["HuggingFaceTB/SmolLM3-3B", "Qwen/Qwen3-1.7B"])
    al.add_argument("--grpo-models", nargs="*", default=["HuggingFaceTB/SmolLM3-3B"])
    a = ap.parse_args()
    {"gen": cmd_gen, "grpo": cmd_grpo, "all": cmd_all}[a.cmd](a)


if __name__ == "__main__":
    main()
