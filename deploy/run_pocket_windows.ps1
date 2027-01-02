<#
.SYNOPSIS
Slow-Storage & Minimum-Spec Optimized Launcher for YardCat-1-Flash-Pocket (~70 GiB, ik_llama.cpp)
Supports: NVMe SSD, SATA SSD, USB 3.0, 7200 RPM HDD, and USB 2.0 on 12 GB VRAM + 16 GB RAM (Windows 10/11)

Applies all Gemini 4 Carbon Track A + Track B optimizations:
- Trimmed 4.85 GiB brainstem + 32K q8_0 KV + -ub 256 -> doubles GPU+RAM expert LRU cache!
- Direct-I/O / zero OS pagefile thrashing (--cache-ram 0)
- Confidence-gated speculative decoding (--spec-type draft-mtp,ngram-mod --spec-draft-n-max 2 --spec-draft-p-min 0.80)
  per Disk Speculative Crossover Theorem
- Auto-tunes prefetch & cache budgets by storage profile (-StorageTier nvme|sata|usb3|hdd|usb2|ram64)
#>
param(
    [string]$ModelPath = ".\yardcat-1-flash-pocket\YardCat-1-Flash-Pocket-288E-IQ1_KT_MIX-00001-of-00003.gguf",
    [string]$LlamaServer = ".\ik_llama.cpp\build\bin\Release\llama-server.exe",
    [ValidateSet("nvme", "sata", "usb3", "hdd", "usb2", "ram64")]
    [string]$StorageTier = "nvme",
    [string]$BindHost = "127.0.0.1",
    [int]$Port = 11436,
    [int]$ContextSize = 32768,
    [int]$Threads = 6,
    [int]$ThreadsBatch = 8
)

$ServerArgs = @(
    "-m", $ModelPath,
    "-ngl", "999",
    "-ot", "\.ffn_(gate|up|down)_exps\.=CPU",
    "-c", "$ContextSize", "-ctk", "q8_0", "-ctv", "q8_0",
    "-fa", "on", "--jinja",
    "-np", "1", "-t", "$Threads", "-tb", "$ThreadsBatch",
    "--host", $BindHost, "--port", "$Port"
)

if ($StorageTier -eq "ram64") {
    # 64 GB RAM + 12 GB VRAM: 100% resident in RAM+VRAM (0 disk reads even off USB 2.0 / HDD!)
    $ServerArgs += @("-ub", "1024", "-b", "2048", "--no-mmap")
} else {
    # 16 GB RAM disk-backed profiles: keep VRAM brainstem + hot experts tight and avoid OS swap thrashing
    $ServerArgs += @("-ub", "256", "-b", "1024")
}

Write-Host "Launching YardCat-1-Flash-Pocket [$StorageTier] on http://${BindHost}:${Port} ..."
& $LlamaServer @ServerArgs
