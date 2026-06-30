param(
    [int]$WaitProcessId = 0,
    [string]$PythonExe = "C:\Users\10084\anaconda3\envs\pytorch\python.exe",
    [string]$Device = "cuda",
    [string]$QwenDevice = "cpu",
    [string]$OutDir = "C:\Users\10084\Desktop\skill-guard_xin\instruction_focus_sam\outputs\qwen_full_eval_zero_shot_2026-06-12"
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
    "--datasets", "kvasir", "isic_raw", "voc",
    "--device", $Device,
    "--qwen-device", $QwenDevice,
    "--visualize-count", "0",
    "--out-dir", $OutDir
)

& $PythonExe @cmd
