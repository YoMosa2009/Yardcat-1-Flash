<#
.SYNOPSIS
Verified Minimum-Spec Launcher for YardCat-1-Flash-288E-UD-Q2_K_XL (101.25 GiB)
Target: 12 GB VRAM + 16 GB System RAM + PCIe NVMe SSD (Windows 10/11, 128K Context)

Uses latest mainline llama.cpp (b13435+):
- Direct-I/O (-lm dio + LLAMA_MOE_CACHE_DIRECT_IO=1) to prevent OS page-cache thrashing
- --cache-ram 0 (overrides llama-server's silent 8 GiB prompt cache default on 16 GB RAM!)
- --moe-cache-host-mib 8192 (reserves ~4.5-5 GiB for Windows OS so pagefile.sys never thrashes)
- Native embedded MTP (--spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0.7)
- Hybrid KDA prefix caching (--cache-reuse-hybrid --reasoning-preserve --reasoning-budget-enable)
#>
param(
    [string]$ModelPath = ".\yardcat-1-flash\UD-Q2_K_XL\YardCat-1-Flash-288E-UD-Q2_K_XL-00001-of-00004.gguf",
    [string]$LlamaServer = ".\llama.cpp\build\bin\Release\llama-server.exe",
    [string]$BindHost = "127.0.0.1",
    [int]$Port = 11436,
    [int]$HostCacheMiB = 8192,
    [int]$Threads = 6,
    [int]$ThreadsBatch = 8
)

$env:LLAMA_MOE_CACHE_DIRECT_IO = "1"

& $LlamaServer `
  -m $ModelPath `
  -ngl 999 -cmoe -lm dio `
  --moe-cache-fit --moe-cache-host-mib $HostCacheMiB --moe-cache-cpu-share 0 `
  --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0.7 `
  -ub 512 -b 2048 `
  -c 131072 -ctk q8_0 -ctv q8_0 --kv-unified --no-context-shift `
  --cache-ram 0 --cache-reuse 256 --cache-reuse-hybrid -sps 0.5 `
  -fa on --jinja --reasoning-format auto --reasoning-preserve --reasoning-budget-enable `
  -np 1 -t $Threads -tb $ThreadsBatch `
  --host $BindHost --port $Port
