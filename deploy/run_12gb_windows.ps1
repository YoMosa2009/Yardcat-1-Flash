<#
.SYNOPSIS
Verified Minimum-Spec Launcher for YardCat-1-Flash-288E-UD-Q2_K_XL (101.25 GiB)
Target: 12 GB VRAM + 16 GB System RAM + PCIe NVMe SSD (Windows 10/11, 32K/128K Context)

Uses latest mainline llama.cpp (b13435+):
- Direct-I/O (-lm dio + LLAMA_MOE_CACHE_DIRECT_IO=1) to prevent OS page-cache thrashing
- --cache-ram 0 (overrides llama-server's silent 8 GiB prompt cache default on 16 GB RAM!)
- --moe-cache-host-mib 9216 (rebalanced 9 GiB RAM LRU + expanded VRAM LRU via -c 32768 -ub 256)
- Confidence-gated native MTP + ngram-mod (--spec-type draft-mtp,ngram-mod --spec-draft-n-max 2 --spec-draft-p-min 0.80)
  per Disk Speculative Crossover Theorem (avoids rejected-draft cold misses on disk-streamed rigs)
- Hybrid KDA prefix caching (--cache-reuse 256 -sps 0.5 --reasoning-preserve)
#>
param(
    [string]$ModelPath = ".\yardcat-1-flash\UD-Q2_K_XL\YardCat-1-Flash-288E-UD-Q2_K_XL-00001-of-00004.gguf",
    [string]$LlamaServer = ".\llama.cpp\build\bin\Release\llama-server.exe",
    [string]$LoraPath = "",
    [string]$BindHost = "127.0.0.1",
    [int]$Port = 11436,
    [int]$ContextSize = 32768,
    [int]$HostCacheMiB = 9216,
    [int]$Threads = 6,
    [int]$ThreadsBatch = 8
)

$env:LLAMA_MOE_CACHE_DIRECT_IO = "1"

$ServerArgs = @(
    "-m", $ModelPath,
    "-ngl", "999", "-cmoe", "-lm", "dio",
    "--moe-cache-fit", "--moe-cache-host-mib", "$HostCacheMiB", "--moe-cache-cpu-share", "0",
    "--spec-type", "draft-mtp,ngram-mod", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.80",
    "-ub", "256", "-b", "2048",
    "-c", "$ContextSize", "-ctk", "q8_0", "-ctv", "q8_0", "--kv-unified", "--no-context-shift",
    "--cache-ram", "0", "--cache-reuse", "256", "-sps", "0.5",
    "-fa", "on", "--jinja", "--reasoning-format", "auto", "--reasoning-preserve",
    "-np", "1", "-t", "$Threads", "-tb", "$ThreadsBatch",
    "--host", $BindHost, "--port", "$Port"
)
if ($LoraPath -ne "") {
    $ServerArgs += @("--lora", $LoraPath)
}

& $LlamaServer @ServerArgs
