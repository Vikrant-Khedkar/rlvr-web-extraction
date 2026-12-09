import argparse, collections, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
CU_PER_HOUR = {"A100": 7.52, "H100": 15.0, "L4": 1.71, "T4": 1.19, "G4": 10.05}


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))
    return ok


def grader_tests():
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", os.path.join(HERE, "test_grader.py")], capture_output=True, text=True, cwd=HERE)
    return check("grader unit tests", p.returncode == 0, p.stdout.strip().splitlines()[-1] if p.stdout.strip() else p.stderr[-300:])


def data_checks(data_dir):
    from grader import score
    ok = True
    sites = collections.defaultdict(dict)
    for split in ["train", "val", "test"]:
        path = os.path.join(data_dir, f"{split}.jsonl")
        if not check(f"data/{split}.jsonl exists", os.path.exists(path)):
            return False
        rows = [json.loads(l) for l in open(path)]
        for r in rows:
            sites[r["vertical"]].setdefault(split, set()).add(r["site"])
        bad = sum(score(json.dumps(r["gold"]), r["gold"], r["schema"])["reward"] < 1.0 for r in rows)
        ok &= check(f"{split}: gold scores 1.0 against itself", bad == 0, f"{bad} rows below 1.0 of {len(rows)}")
        empty = sum(all(not v for v in r["gold"].values()) for r in rows)
        ok &= check(f"{split}: no page with every field empty", empty == 0, f"{empty} pages")
    leaks = {v: (s["train"] & s.get("val", set())) | (s["train"] & s.get("test", set())) | (s.get("val", set()) & s.get("test", set())) for v, s in sites.items()}
    ok &= check("no website shared across splits", not any(leaks.values()), str({k: sorted(v) for k, v in leaks.items() if v}))
    return ok


def setup_check_passed(log_path, scope="all"):
    if not os.path.exists(log_path):
        return check("GPU setup check passed", False, f"{log_path} missing")
    if scope == "gen":
        gens = [json.loads(l[l.index("{"):]) for l in open(log_path) if '"check": "gen"' in l and l.lstrip().startswith("{")]
        ok = len(gens) >= 2 and all(g.get("pass") for g in gens)
        return check("GPU setup check (generation) passed", ok, ", ".join(f"{g['model']}={g['pass']}" for g in gens))
    lines = [l for l in open(log_path) if l.startswith("SUMMARY ")]
    passed = bool(lines) and json.loads(lines[-1][8:]).get("all_pass") is True
    return check("GPU setup check passed", passed, lines[-1].strip()[:200] if lines else "no SUMMARY line")


def cost_check(gpu, hours, cap):
    est = CU_PER_HOUR.get(gpu, 15.0) * hours
    return check(f"cost estimate {gpu} {hours:.2f}h", est <= cap, f"{est:.1f} CU vs cap {cap}")


def grpo_config_checks(cfg):
    ok = True
    outer = cfg
    cfg = cfg.get("grpo", cfg)
    ng = cfg["num_generations"]
    eff = cfg["per_device_train_batch_size"] * cfg.get("gradient_accumulation_steps", 1)
    ok &= check("num_generations >= 2", ng >= 2, str(ng))
    ok &= check("effective batch divisible by num_generations", eff % ng == 0, f"{eff} % {ng}")
    ok &= check("max_completion_length covers answers", cfg["max_completion_length"] >= 256, str(cfg["max_completion_length"]))
    ok &= check("thinking mode set explicitly", "enable_thinking" in cfg.get("chat_template_kwargs", {}), str(cfg.get("chat_template_kwargs")))
    ok &= check("checkpointing enabled", cfg.get("save_steps", 0) > 0, str(cfg.get("save_steps")))
    micro = cfg["per_device_train_batch_size"] * (outer.get("max_prompt_tokens", 4096) + cfg["max_completion_length"])
    ok &= check("micro-batch tokens fit A100 40GB with colocated vLLM", micro <= 16384, f"{micro} tokens (8 x 3.7k OOMed on 2026-12-09)")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "data"))
    ap.add_argument("--setup-log", default=os.path.join(HERE, "results", "setup_check", "run.log"))
    ap.add_argument("--gpu", default="A100")
    ap.add_argument("--hours", type=float, required=True)
    ap.add_argument("--cap", type=float, required=True)
    ap.add_argument("--grpo-config", default=None)
    ap.add_argument("--setup-scope", choices=["all", "gen"], default="all")
    a = ap.parse_args()
    sys.path.insert(0, HERE)
    ok = grader_tests()
    ok &= data_checks(a.data)
    ok &= setup_check_passed(a.setup_log, a.setup_scope)
    ok &= cost_check(a.gpu, a.hours, a.cap)
    if a.grpo_config:
        ok &= grpo_config_checks(json.load(open(a.grpo_config)))
    print("PREFLIGHT " + ("GREEN" if ok else "RED"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
