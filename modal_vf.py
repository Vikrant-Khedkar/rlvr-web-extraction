import os, subprocess, time, urllib.request

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm", "verifiers", "uv")
    .env({"HF_HOME": "/hf", "VLLM_USE_FLASHINFER_SAMPLER": "0", "PRIME_API_KEY": "local"})
    .add_local_dir(os.path.join(HERE, "hub/swde_extraction"), "/env", copy=True)
    .run_commands("pip install -e /env")
)
app = modal.App("p1-vf", image=image)
runs = modal.Volume.from_name("p1-runs")
hf = modal.Volume.from_name("p1-hf-cache")


@app.function(gpu="H100", timeout=3600, volumes={"/runs": runs, "/hf": hf})
def live(adapter: str = "sft_s0/train_s0/final_adapter", n: int = 100):
    os.makedirs("/runs/vf_live", exist_ok=True)
    log = open("/runs/vf_live/server.log", "w")
    srv = subprocess.Popen(
        ["vllm", "serve", "HuggingFaceTB/SmolLM3-3B", "--enable-lora", "--max-lora-rank", "64", "--max-model-len", "4096",
         "--lora-modules", f"m=/runs/{adapter}", "--default-chat-template-kwargs", '{"enable_thinking": false}', "--port", "8000"],
        stdout=log, stderr=subprocess.STDOUT)
    for _ in range(120):
        try:
            urllib.request.urlopen("http://localhost:8000/health", timeout=2)
            break
        except Exception:
            if srv.poll() is not None:
                raise SystemExit(open("/runs/vf_live/server.log").read()[-3000:])
            time.sleep(5)
    r = subprocess.run(
        ["vf-run", "swde-extraction", "-m", "m", "-n", str(n), "-c", "64", "-o", "/runs/vf_live/out",
         "--client.base-url", "http://localhost:8000/v1", "--env.agent.runtime.type", "subprocess", "--env.agent.sampling.temperature", "0", "--env.agent.sampling.max-tokens", "512"],
        capture_output=True, text=True)
    srv.terminate()
    runs.commit()
    return r.returncode, r.stdout[-4000:], r.stderr[-4000:]


@app.local_entrypoint()
def main(n: int = 100):
    rc, out, err = live.remote(n=n)
    print("rc", rc)
    print(out)
    print(err)
