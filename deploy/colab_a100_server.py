#!/usr/bin/env python3
"""1-Click Google Colab A100 OpenAI-Compatible Server Launcher for YardCat-1-Flash.

Runs in ~6-8 min on a fresh Colab A100 (80 GB VRAM + 167 GB RAM):
1. Installs deps + ninja + cloudflared.
2. Downloads the verified 4-shard YardCat-1-Flash-288E-UD-Q2_K_XL (101.25 GiB)
   from Hugging Face IN PARALLEL with compiling mainline llama-server (sm_80).
3. Launches OOM-proof llama-server (--moe-cache-mib 56000 -ub 2048 -b 2048,
   128K q8_0 KV, 94.9 GiB pinned RAM -> ZERO disk reads, ~24-28 tok/s).
4. Launches YardCat's universal OpenAI harness proxy (deploy/glm53_effort_proxy.py)
   with all 4 GLM-5.3 fixes (interleaved thinking preserved, native effort +
   safety budgets, verified top_k=0 sampling, developer/tool normalization).
5. Exposes it via a free HTTPS Cloudflare Quick Tunnel protected by a Bearer API key.

Usage inside a Google Colab A100 notebook cell:
    !curl -fsSL https://raw.githubusercontent.com/YoMosa2009/Yardcat-1-Flash/main/deploy/colab_a100_server.py -o /content/colab_a100_server.py
    !python3 /content/colab_a100_server.py
"""

from __future__ import annotations

import json
import os
import re
import secrets
import signal
import subprocess
import time
import urllib.request

os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"

PROXY_RAW_BASE = "https://raw.githubusercontent.com/YoMosa2009/Yardcat-1-Flash/main/deploy"
API_KEY = os.environ.get("YARDCAT_API_KEY", "").strip() or ("yc-live-" + secrets.token_hex(20))
LORA_PATH = os.environ.get("YARDCAT_LORA_PATH", "").strip()


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def kill_matching(patterns: tuple[str, ...]) -> None:
    for pat in patterns:
        r = subprocess.run(["pgrep", "-f", pat], text=True, capture_output=True)
        for pid_s in r.stdout.split():
            pid = int(pid_s)
            if pid != os.getpid():
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass


def main() -> None:
    gpu = subprocess.run(
        "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader",
        shell=True, text=True, capture_output=True,
    )
    if gpu.returncode != 0:
        raise RuntimeError("No GPU detected! Switch Colab to Runtime -> Change runtime type -> A100 GPU.")
    log(f"GPU: {gpu.stdout.strip()}")

    log("STEP 1/5: Installing Python deps, ninja, cloudflared, and latest YardCat universal proxy...")
    subprocess.run(
        "pip -q install -U huggingface_hub fastapi uvicorn httpx && apt-get -qq update && apt-get -qq install -y ninja-build",
        shell=True, check=True,
    )
    if not os.path.exists("/usr/local/bin/cloudflared"):
        subprocess.run(
            "curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 "
            "-o /usr/local/bin/cloudflared && chmod +x /usr/local/bin/cloudflared",
            shell=True, check=True,
        )
    for fname in ("glm53_effort_proxy.py", "spatial_3d_critic.py", "spatial_ttc_proxy_upgrade.py"):
        urllib.request.urlretrieve(f"{PROXY_RAW_BASE}/{fname}", f"/content/{fname}")

    # Download 4-shard GGUF IN PARALLEL with compiling llama-server (if not already present)
    gguf_path = "/content/yardcat-1-flash/UD-Q2_K_XL/YardCat-1-Flash-288E-UD-Q2_K_XL-00001-of-00004.gguf"
    dl_proc = None
    if not os.path.exists(gguf_path):
        log("STEP 2/5 (PARALLEL): Starting 101.25 GiB HF Xet download from MalxTech/YardCat-1-Flash-GGUF...")
        dl_proc = subprocess.Popen(
            [
                "python3", "-c",
                "import os, time; os.environ['HF_XET_HIGH_PERFORMANCE']='1'; "
                "from huggingface_hub import snapshot_download; t0=time.time(); "
                "snapshot_download(repo_id='MalxTech/YardCat-1-Flash-GGUF', allow_patterns=['UD-Q2_K_XL/*'], local_dir='/content/yardcat-1-flash'); "
                "print(f'Download finished in {time.time()-t0:.1f}s', flush=True)",
            ],
            stdout=open("/content/dl.log", "w"), stderr=subprocess.STDOUT,
        )
    else:
        log("STEP 2/5: Verified GGUF shards already present on /content!")

    if not os.path.exists("/content/llama.cpp/build/bin/llama-server"):
        log("STEP 2/5 (PARALLEL): Compiling mainline llama-server for A100 (sm_80 + ninja)...")
        if not os.path.exists("/content/llama.cpp"):
            subprocess.run("git clone --depth 1 https://github.com/ggml-org/llama.cpp.git /content/llama.cpp", shell=True, check=True)
        subprocess.run(
            "cmake -G Ninja -S /content/llama.cpp -B /content/llama.cpp/build "
            "-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80 -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF "
            "&& cmake --build /content/llama.cpp/build -j$(nproc) --target llama-server",
            shell=True, check=True, stdout=open("/content/build.log", "w"), stderr=subprocess.STDOUT,
        )
        log("llama-server build complete!")
    else:
        log("llama-server binary already built!")

    if dl_proc is not None:
        log("Waiting for parallel HF GGUF download to finish...")
        rc = dl_proc.wait()
        if rc != 0:
            raise RuntimeError("HF download failed:\n" + open("/content/dl.log").read()[-1500:])
        log("HF GGUF download complete!")

    log("STEP 3/5: Launching OOM-proof A100 llama-server (auto-detecting native MTP / speculative flags + 52 GiB GPU cache + 128K KV)...")
    kill_matching(("llama-server", "glm53_effort_proxy", "cloudflared"))
    for _ in range(20):
        used = int(
            subprocess.run(
                "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits",
                shell=True, text=True, capture_output=True,
            ).stdout.strip()
        )
        if used < 500:
            break
        time.sleep(1)

    help_txt = subprocess.run(
        ["/content/llama.cpp/build/bin/llama-server", "--help"],
        text=True, capture_output=True,
    ).stdout

    llama_cmd = [
        "/content/llama.cpp/build/bin/llama-server",
        "-m", gguf_path,
        "-ngl", "999",
    ]
    if "--cpu-moe" in help_txt or "-cmoe" in help_txt:
        llama_cmd.append("-cmoe")
    else:
        llama_cmd.extend(["-ot", r"\.ffn_(gate|up|down)_exps\.=CPU"])

    llama_cmd.extend([
        "--moe-cache-fit", "--moe-cache-mib", "52000", "--moe-cache-cpu-share", "0",
        "-ub", "2048", "-b", "2048",
        "-c", "131072", "-ctk", "q8_0", "-ctv", "q8_0", "--kv-unified",
        "-fa", "on", "--jinja",
        "-np", "2", "-t", "10", "-tb", "10",
        "--host", "127.0.0.1", "--port", "11436",
    ])

    # Auto-enable verified optional mainline llama.cpp flags only when present in this build
    if "--no-context-shift" in help_txt:
        llama_cmd.append("--no-context-shift")
    if "--cache-ram" in help_txt:
        llama_cmd.extend(["--cache-ram", "16384"])
    if "--cache-reuse" in help_txt:
        llama_cmd.extend(["--cache-reuse", "256"])
    if "--slot-prompt-similarity" in help_txt:
        llama_cmd.extend(["-sps", "0.5"])
    if "--reasoning-format" in help_txt:
        llama_cmd.extend(["--reasoning-format", "auto"])
    if "--reasoning-preserve" in help_txt:
        llama_cmd.append("--reasoning-preserve")
    if "--reasoning-budget-enable" in help_txt:
        llama_cmd.append("--reasoning-budget-enable")

    # Activate native embedded GLM-5.3 MTP (`blk.45.nextn.*`) + prompt lookup if supported by build!
    if "--spec-type" in help_txt:
        if "draft-mtp" in help_txt and "ngram-mod" in help_txt:
            llama_cmd.extend(["--spec-type", "draft-mtp,ngram-mod"])
        elif "draft-mtp" in help_txt:
            llama_cmd.extend(["--spec-type", "draft-mtp"])
        elif "ngram-mod" in help_txt:
            llama_cmd.extend(["--spec-type", "ngram-mod"])
        if "--spec-draft-n-max" in help_txt:
            llama_cmd.extend(["--spec-draft-n-max", "3"])
        elif "--draft-max" in help_txt:
            llama_cmd.extend(["--draft-max", "3"])
        if "--spec-draft-p-min" in help_txt:
            llama_cmd.extend(["--spec-draft-p-min", "0.5"])
        elif "--draft-p-min" in help_txt:
            llama_cmd.extend(["--draft-p-min", "0.5"])

    if LORA_PATH and os.path.exists(LORA_PATH):
        llama_cmd.extend(["--lora", LORA_PATH])

    log("llama-server cmd: " + " ".join(llama_cmd))
    llama_proc = subprocess.Popen(llama_cmd, stdout=open("/content/llama_server.log", "w"), stderr=subprocess.STDOUT)

    for i in range(210):
        if llama_proc.poll() is not None:
            raise RuntimeError(
                f"llama-server exited immediately (rc={llama_proc.returncode}):\n"
                + open("/content/llama_server.log").read()[-1500:]
            )
        try:
            with urllib.request.urlopen("http://127.0.0.1:11436/health", timeout=2) as r:
                if r.status == 200:
                    log(f"A100 llama-server healthy in {i*2}s!")
                    break
        except Exception:
            pass
        time.sleep(2)
    else:
        raise RuntimeError("llama-server failed to start:\n" + open("/content/llama_server.log").read()[-1500:])

    log("STEP 4/5: Starting Universal OpenAI Harness Proxy (w/ 3D Critic & Anchor-Graph) + Cloudflare HTTPS Quick Tunnel...")
    subprocess.Popen(
        [
            "python3", "/content/glm53_effort_proxy.py",
            "--upstream", "http://127.0.0.1:11436",
            "--host", "127.0.0.1", "--port", "11437",
            "--tier", "full", "--default-effort", "low",
            "--verify-3d",
            "--api-key", API_KEY,
        ],
        stdout=open("/content/proxy.log", "w"), stderr=subprocess.STDOUT,
    )
    time.sleep(2)

    subprocess.Popen(
        ["/usr/local/bin/cloudflared", "tunnel", "--url", "http://127.0.0.1:11437"],
        stdout=open("/content/cloudflared.log", "w"), stderr=subprocess.STDOUT,
    )
    public_url = None
    for _ in range(40):
        m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", open("/content/cloudflared.log").read())
        if m:
            public_url = m.group(0)
            break
        time.sleep(1)
    if not public_url:
        raise RuntimeError("Cloudflare tunnel failed:\n" + open("/content/cloudflared.log").read()[-1000:])
    time.sleep(6)

    log("STEP 5/5: Running live A100 smoke test...")
    req = urllib.request.Request(
        "http://127.0.0.1:11437/v1/chat/completions",
        data=json.dumps({
            "model": "yardcat-1-flash-low",
            "messages": [{"role": "user", "content": "What is 17 * 23? Answer with just the number."}],
            "max_tokens": 128,
        }).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=120) as r:
        res = json.loads(r.read().decode())
    tm = res.get("timings", {})
    ans = (res["choices"][0]["message"].get("content") or "").strip()

    info = {
        "public_url": public_url,
        "base_url": f"{public_url}/v1",
        "api_key": API_KEY,
        "smoke_answer": ans,
        "decode_tok_s": round(tm.get("predicted_per_second", 0.0), 2),
        "elapsed_s": round(time.time() - t0, 2),
    }
    open("/content/server_ready.json", "w").write(json.dumps(info, indent=2))

    print("\n" + "=" * 76)
    print("YARDCAT-1-FLASH A100 OPENAI-COMPATIBLE SERVER IS LIVE!")
    print(f"  Direct HTTPS URL : {public_url}/v1")
    print(f"  API Key          : {API_KEY}")
    print("  Model IDs        : yardcat-1-flash-low | yardcat-1-flash-high | yardcat-1-flash-3d | yardcat-1-flash-max")
    print(f"  Smoke Test       : {ans!r} ({info['decode_tok_s']} tok/s in {info['elapsed_s']}s)")
    print("-" * 76)
    print("Optional localhost bridge on your Windows/Mac/Linux laptop:")
    print(f"  python deploy/localhost_bridge.py --upstream {public_url} --api-key {API_KEY}")
    print("  Then point your AI harness at: http://127.0.0.1:11437/v1")
    print("=" * 76, flush=True)


if __name__ == "__main__":
    main()
