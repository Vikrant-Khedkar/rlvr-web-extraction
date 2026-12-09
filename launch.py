import argparse, fcntl, json, os, re, subprocess, sys, time

REMOTE = "/content/job"
CU_PER_HOUR = {"A100": 7.52, "H100": 15.0, "L4": 1.71, "T4": 1.19, "G4": 10.05, "CPU": 0.1}
LOCK = os.path.expanduser("~/.config/colab-cli/.launch.lock")


def colab(*args, inp=None, check=False, timeout=600, retries=1):
    for attempt in range(retries):
        with open(LOCK, "a") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            try:
                p = subprocess.run(["colab", *args], input=inp, capture_output=True, text=True, timeout=timeout)
            except subprocess.TimeoutExpired:
                if attempt == retries - 1:
                    raise
                log(f"colab {args[0]} timed out after {timeout}s, retry {attempt + 1}")
                continue
            finally:
                fcntl.flock(lk, fcntl.LOCK_UN)
        if p.returncode == 0 or attempt == retries - 1:
            break
        time.sleep(10)
    if check and p.returncode != 0:
        raise RuntimeError(f"colab {' '.join(args)} failed: {p.stderr[-1500:]}")
    return p


def balance():
    m = re.search(r"balance:\s*([\d.]+)", colab("usage").stdout)
    return float(m.group(1)) if m else None


def session_alive(name):
    return name in colab("sessions").stdout


def remote_py(name, code, timeout=300):
    p = colab("exec", "-s", name, inp=code, timeout=timeout, retries=2)
    return p.stdout


def log(msg):
    print(f"[launch {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def allocate(name, gpus, wait_min):
    deadline = time.time() + wait_min * 60
    while True:
        for g in gpus:
            p = colab("new", "-s", name, *([] if g == "CPU" else ["--gpu", g]), timeout=900)
            if p.returncode == 0 and session_alive(name):
                log(f"allocated {g}")
                return g
            log(f"{g} unavailable: {p.stderr.strip().splitlines()[-1][:160] if p.stderr.strip() else p.returncode}")
        if time.time() > deadline:
            return None
        time.sleep(120)


def start_job(name, files, cmd):
    colab("exec", "-s", name, inp=f"import os; os.makedirs('{REMOTE}', exist_ok=True)", check=True, timeout=90, retries=3)
    for f in files:
        colab("upload", "-s", name, f, f"{REMOTE}/{os.path.basename(f)}", check=True, timeout=300, retries=3)
    code = (
        "import subprocess, os\n"
        f"if not os.path.exists('{REMOTE}/run.log'): subprocess.Popen(['bash','-c', {json.dumps(f'cd {REMOTE} && ( {cmd} ) > run.log 2>&1; echo $? > EXIT')}], start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True)\n"
        "print('started')\n"
    )
    t0 = time.time()
    out = remote_py(name, code, timeout=120)
    log(f"start call returned in {time.time() - t0:.1f}s")
    if "started" not in out:
        raise RuntimeError(f"job did not start: {out[-500:]}")


def status(name):
    code = (
        "import os, json\n"
        f"d='{REMOTE}'\n"
        "e=open(d+'/EXIT').read().strip() if os.path.exists(d+'/EXIT') else None\n"
        "t=open(d+'/run.log').read()[-1200:] if os.path.exists(d+'/run.log') else ''\n"
        "print('STATUS '+json.dumps({'exit':e,'tail':t}))\n"
    )
    out = remote_py(name, code, timeout=120)
    m = [l for l in out.splitlines() if l.startswith("STATUS ")]
    return json.loads(m[-1][7:]) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--gpus", nargs="+", default=["A100", "H100", "L4"])
    ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--cmd", required=True)
    ap.add_argument("--outputs", nargs="*", default=[])
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--max-hours", type=float, default=2.0)
    ap.add_argument("--max-cu", type=float, default=20.0)
    ap.add_argument("--alloc-wait-min", type=float, default=60.0)
    ap.add_argument("--poll-s", type=int, default=60)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    b0 = balance()
    log(f"balance {b0}")
    rc = 1
    try:
        gpu, t_alloc = a.gpus[0], time.time()
        if session_alive(a.name) and status(a.name) is not None:
            log("session exists, reattaching")
        else:
            gpu = allocate(a.name, a.gpus, a.alloc_wait_min)
            t_alloc = time.time()
            if gpu is None:
                log("no GPU allocated before deadline")
                return 2
            start_job(a.name, a.files, a.cmd)
            log("job started")
        t0, last_tail, fails = time.time(), "", 0
        while True:
            time.sleep(a.poll_s)
            try:
                st = status(a.name)
                fails = 0 if st else fails + 1
            except subprocess.TimeoutExpired:
                st, fails = None, fails + 1
            if fails >= 5:
                log("lost contact with session 5 polls in a row")
                rc = 4
                break
            if st and st["tail"] != last_tail:
                new = st["tail"][len(last_tail):] if st["tail"].startswith(last_tail) else st["tail"]
                print(new, end="" if new.endswith("\n") else "\n", flush=True)
                last_tail = st["tail"]
            spent = (time.time() - t_alloc) / 3600 * CU_PER_HOUR[gpu]
            if st and st["exit"] is not None:
                rc = int(st["exit"])
                log(f"job exited {rc}, this job ~{spent:.2f} CU on {gpu}")
                break
            if spent > a.max_cu:
                log(f"CU cap hit: this job ~{spent:.2f} > {a.max_cu} on {gpu}")
                rc = 5
                break
            if time.time() - t0 > a.max_hours * 3600:
                log("wall-time cap hit")
                rc = 6
                break
        for o in ["run.log", *a.outputs]:
            p = colab("download", "-s", a.name, f"{REMOTE}/{o}", os.path.join(a.outdir, os.path.basename(o)))
            log(f"download {o}: {'ok' if p.returncode == 0 else 'missing'}")
    finally:
        colab("stop", "-s", a.name)
        alive = session_alive(a.name)
        b1 = balance()
        log(f"stopped={not alive} balance {b1} spent {(b0 - b1) if None not in (b0, b1) else '?'}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
