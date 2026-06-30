param(
    [int]$WaitProcessId = 0,
    [string]$PythonExe = "C:\Users\10084\anaconda3\envs\pytorch\python.exe",
    [string]$Device = "cuda",
    [string]$QwenDevice = "cpu",
    [string]$OutDir = "C:\Users\10084\Desktop\skill-guard_xin\instruction_focus_sam\outputs\qwen_kvasir_voc_500_2026-06-12"
)

$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $projectRoot

if ($WaitProcessId -gt 0) {
    while ($true) {
        $proc = Get-Process -Id $WaitProcessId -ErrorAction SilentlyContinue
        if (-not $proc) {
            break
        }
        Start-Sleep -Seconds 15
    }
}

$cmd = @(
    "experiments\run_qwen_full_evaluation.py",
    "--datasets", "kvasir", "voc",
    "--device", $Device,
    "--qwen-device", $QwenDevice,
    "--visualize-count", "0",
    "--kvasir-max-samples", "500",
    "--voc-max-samples", "500",
    "--gc-interval", "10",
    "--out-dir", $OutDir
)

& $PythonExe @cmd
