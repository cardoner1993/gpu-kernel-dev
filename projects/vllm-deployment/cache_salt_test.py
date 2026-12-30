"""Does cache_salt keep tenants apart? Counts cached tokens per request on a Modal L4.

    uv run modal run cache_salt_test.py
"""
import modal

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REPS = 10
app = modal.App("vllm-salt-test")
vol = modal.Volume.from_name("hf-cache", create_if_missing=True)


def run(version):
    import json, statistics, subprocess, time, urllib.request, uuid

    base = "http://127.0.0.1:8000"
    p = subprocess.Popen(["vllm", "serve", MODEL, "--host", "127.0.0.1", "--max-model-len", "4096",
                          "--enable-prefix-caching"])

    def get(path):
        return urllib.request.urlopen(base + path, timeout=10).read().decode()

    def hits():
        return sum(float(l.rsplit(" ", 1)[1]) for l in get("/metrics").splitlines()
                   if l.startswith(("vllm:prefix_cache_hits_total", "vllm:prefix_cache_hits{")))

    def ask(prompt, salt, chat):
        body = {"model": MODEL, "max_tokens": 1, "temperature": 0, "cache_salt": salt}
        body |= {"messages": [{"role": "user", "content": prompt}]} if chat else {"prompt": prompt}
        req = urllib.request.Request(base + ("/v1/chat/completions" if chat else "/v1/completions"),
                                     json.dumps(body).encode(), {"Content-Type": "application/json"})
        before = hits()
        t = time.perf_counter()
        usage = json.load(urllib.request.urlopen(req, timeout=60))["usage"]
        ms = (time.perf_counter() - t) * 1000
        time.sleep(1)
        return hits() - before, ms, usage["prompt_tokens"]

    out = {"version": version}
    try:
        while True:
            if p.poll() is not None:
                return out | {"error": f"server exit {p.returncode}"}
            try:
                get("/health")
                break
            except OSError:
                time.sleep(2)
        out["served_version"] = json.loads(get("/version"))["version"]
        for chat in (False, True):
            ask("warm up", "w", chat)
            rows = []
            for _ in range(REPS):
                prompt = " ".join(uuid.uuid4().hex for _ in range(40))
                rows.append([ask(prompt, s, chat) for s in ("tenant-a", "tenant-b", "tenant-a")])
            out["chat" if chat else "completions"] = {
                name: {"hits": [r[i][0] for r in rows],
                       "median_ms": round(statistics.median(r[i][1] for r in rows), 1)}
                for i, name in enumerate(("A_first", "B_same_prompt", "A_again"))
            } | {"prompt_tokens": [r[0][2] for r in rows]}
        return out
    except Exception as e:
        return out | {"error": repr(e)}
    finally:
        p.terminate()


def image(vllm, transformers=None):
    return (modal.Image.debian_slim(python_version="3.12")
            .pip_install(f"vllm=={vllm}", *([f"transformers=={transformers}"] if transformers else []),
                         "huggingface_hub[hf_transfer]")
            .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"}))


opts = dict(gpu="L4", timeout=600, volumes={"/root/.cache/huggingface": vol})


@app.function(image=image("0.9.2", "4.53.2"), **opts)
def v0_9_2():
    return run("0.9.2")


@app.function(image=image("0.10.0", "4.53.2"), **opts)
def v0_10_0():
    return run("0.10.0")


@app.function(image=image("0.10.2", "4.55.2"), **opts)
def v0_10_2():
    return run("0.10.2")


@app.function(image=image("0.36.0"), **opts)
def v0_36_0():
    return run("0.36.0")


@app.local_entrypoint()
def main(only: str = ""):
    import json
    fns = {"0.9.2": v0_9_2, "0.10.0": v0_10_0, "0.10.2": v0_10_2, "0.36.0": v0_36_0}
    calls = [f.spawn() for v, f in fns.items() if only in ("", v)]
    for c in calls:
        print("RESULT", json.dumps(c.get()))
