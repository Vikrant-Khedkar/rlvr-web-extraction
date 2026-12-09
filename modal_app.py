import json, os, subprocess, threading, time

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = ["train_grpo.py", "train_sft.py", "train_dpo.py", "data.py", "grader.py", "grader_idf.json", "setup_check.py", "eval.py"]
DATA = ["data/train.jsonl", "data/val.jsonl", "data/test.jsonl", "data/sft_rs.jsonl", "data/sft_rs_v3.jsonl", "data/dpo_pairs.jsonl"]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("trl[vllm]", "peft")
    .env({"HF_HOME": "/hf", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "VLLM_USE_FLASHINFER_SAMPLER": "0"})
)
for f in CODE:
    image = image.add_local_file(os.path.join(HERE, f), f"/app/{f}")
image = image.add_local_dir(os.path.join(HERE, "configs"), "/app/configs")
for f in DATA:
    image = image.add_local_file(os.path.join(HERE, f), f"/app/{os.path.basename(f)}")

app = modal.App("p1-rlvr", image=image)
runs = modal.Volume.from_name("p1-runs", create_if_missing=True)
hf = modal.Volume.from_name("p1-hf-cache", create_if_missing=True)


def run(cmd, log):
    with open(log, "a") as f:
        p = subprocess.run(cmd, shell=True, cwd="/app", stdout=f, stderr=subprocess.STDOUT)
    return p.returncode


def keep_committing(stop):
    while not stop.wait(300):
        runs.commit()


@app.function(gpu="H100", timeout=6 * 3600, volumes={"/runs": runs, "/hf": hf}, retries=modal.Retries(max_retries=2, initial_delay=10.0))
def train(script: str, config: str, seed: int, name: str, max_steps: int = 0, eval_split: str = "val.jsonl", init: str = ""):
    out = f"/runs/{name}"
    os.makedirs(out, exist_ok=True)
    log = f"{out}/run.log"
    stop = threading.Event()
    threading.Thread(target=keep_committing, args=(stop,), daemon=True).start()
    t0 = time.time()
    run("pip list 2>/dev/null | grep -iE '^(vllm|trl|peft|transformers|torch) '", log)
    steps = f"--max-steps {max_steps}" if max_steps else ""
    resume = "--resume" if script == "train_grpo.py" else ""
    if init:
        resume += f" --init-adapter /runs/{init.format(seed=seed)}"
    rc = run(f"python {script} --config configs/{config} --seed {seed} --output-dir {out}/train {steps} {resume}", log)
    adapter = f"{out}/train_s{seed}/final_adapter"
    if rc in (0, 2) and os.path.isdir(adapter):
        merged = f"{out}/train_s{seed}/init_merged"
        base = merged if os.path.isdir(merged) else "HuggingFaceTB/SmolLM3-3B"
        run(f"python eval.py --model {base} --lora {adapter} --modes no_think --data {eval_split} --out {out}/eval", log)
    stop.set()
    result = {"name": name, "script": script, "rc": rc, "wall_s": round(time.time() - t0, 1), "gpu": "H100"}
    json.dump(result, open(f"{out}/modal_summary.json", "w"))
    runs.commit()
    hf.commit()
    return result


@app.function(gpu="H100", timeout=3600, volumes={"/runs": runs, "/hf": hf})
def evaluate(name: str, adapter: str, base: str = "HuggingFaceTB/SmolLM3-3B", split: str = "val.jsonl"):
    out = f"/runs/{name}"
    os.makedirs(out, exist_ok=True)
    lora = f"--lora /runs/{adapter}" if adapter else ""
    rc = run(f"python eval.py --model {base} {lora} --modes no_think --data {split} --out {out}/eval", f"{out}/eval.log")
    runs.commit()
    hf.commit()
    return {"name": name, "rc": rc}


@app.local_entrypoint()
def evals(names: str, split: str = "val.jsonl"):
    calls = []
    for n in names.split(","):
        prefix, seed = n.rsplit("_s", 1)
        calls.append(evaluate.spawn(n, f"{n}/train_s{seed}/final_adapter", "HuggingFaceTB/SmolLM3-3B", split))
    for c in calls:
        print(json.dumps(c.get()))


@app.function(gpu="H100", timeout=3600, volumes={"/runs": runs, "/hf": hf})
def release(name: str = "sftgrpo4_s2"):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    seed = name.rsplit("_s", 1)[1]
    t, out = f"/runs/{name}/train_s{seed}", f"/runs/release/{name}"
    if not os.path.exists(f"{out}/model.safetensors"):
        m = AutoModelForCausalLM.from_pretrained(f"{t}/init_merged", dtype=torch.bfloat16)
        m = PeftModel.from_pretrained(m, f"{t}/final_adapter").merge_and_unload()
        m.save_pretrained(out, safe_serialization=True)
        AutoTokenizer.from_pretrained(f"{t}/init_merged").save_pretrained(out)
        runs.commit()
    rc = run(f"python eval.py --model {out} --modes no_think --data val.jsonl --out {out}/eval_val", f"{out}/eval.log")
    runs.commit()
    return {"name": name, "rc": rc}


@app.local_entrypoint()
def rel(name: str = "sftgrpo4_s2"):
    print(json.dumps(release.remote(name)))


@app.local_entrypoint()
def tests(names: str):
    calls = []
    for n in names.split(","):
        if n == "base":
            calls.append(evaluate.spawn("test_base", "", "HuggingFaceTB/SmolLM3-3B", "test.jsonl"))
            continue
        seed = n.rsplit("_s", 1)[1]
        t = f"{n}/train_s{seed}"
        base = f"/runs/{t}/init_merged" if n.startswith("sftgrpo") else "HuggingFaceTB/SmolLM3-3B"
        calls.append(evaluate.spawn(f"test_{n}", f"{t}/final_adapter", base, "test.jsonl"))
    for c in calls:
        print(json.dumps(c.get()))


@app.local_entrypoint()
def main(script: str = "train_grpo.py", config: str = "full_grpo_v3.json", seeds: str = "1,2", prefix: str = "full", max_steps: int = 0, init: str = ""):
    calls = [train.spawn(script, config, int(s), f"{prefix}_s{s}", max_steps, "val.jsonl", init) for s in seeds.split(",")]
    for c in calls:
        print(json.dumps(c.get()))
