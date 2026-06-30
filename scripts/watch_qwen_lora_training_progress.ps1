param(
  [string]$LogDir = "C:\Users\10084\Desktop\skill-guard_xin\instruction_focus_sam\outputs\qwen_two_round_manual_train_logs_2026-06-13_e3_resumable",
  [string]$CheckpointDir = "C:\Users\10084\Desktop\skill-guard_xin\instruction_focus_sam\outputs\qwen_two_round_lora_full_2026-06-13\full_lora_e3_resumable_checkpoint",
  [string]$PythonExe = "C:\Users\10084\anaconda3\envs\pytorch\python.exe",
  [int]$Epochs = 3,
  [int]$TrainRows = 8000,
  [int]$BatchSize = 1,
  [int]$RefreshSeconds = 3,
  [switch]$Once
)

$ErrorActionPreference = "Stop"

$stdoutPath = Join-Path $LogDir "train_full.stdout.log"
$stderrPath = Join-Path $LogDir "train_full.stderr.log"
$resumePath = Join-Path $CheckpointDir "resume_state.pt"
$stepsPerEpoch = [Math]::Ceiling($TrainRows / [double]$BatchSize)
$totalSteps = $stepsPerEpoch * $Epochs

function Get-ResumeInfo {
  param(
    [string]$PythonExePath,
    [string]$ResumeStatePath
  )

  if (-not (Test-Path $ResumeStatePath)) {
    return $null
  }

  $script = @"
import json
from pathlib import Path
import torch

path = Path(r'''$ResumeStatePath''')
if not path.exists():
    print("null")
else:
    state = torch.load(path, map_location="cpu")
    payload = {
        "epoch_index": int(state["epoch_index"]),
        "completed_steps_in_epoch": int(state["completed_steps_in_epoch"]),
        "train_steps": int(state["train_steps"]),
    }
    print(json.dumps(payload, ensure_ascii=False))
"@
  $raw = $script | & $PythonExePath -
  if (-not $raw -or $raw.Trim() -eq "null") {
    return $null
  }
  return $raw | ConvertFrom-Json
}

function Get-LatestTrainLog {
  param([string]$StdoutFile)

  if (-not (Test-Path $StdoutFile)) {
    return $null
  }
  $lines = Get-Content $StdoutFile -Tail 100
  if (-not $lines) {
    return $null
  }
  $jsonCandidates = @($lines | Where-Object { $_.Trim() -match '^\{.*\}$' })
  [array]::Reverse($jsonCandidates)
  foreach ($line in $jsonCandidates) {
    try {
      $parsed = $line | ConvertFrom-Json
      if ($null -ne $parsed.epoch -and $null -ne $parsed.step -and $null -ne $parsed.loss) {
        return $parsed
      }
    } catch {
      continue
    }
  }
  return $null
}

function Get-GpuInfo {
  $gpuRaw = nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits 2>$null
  if (-not $gpuRaw) {
    return $null
  }
  $parts = $gpuRaw.Split(",") | ForEach-Object { $_.Trim() }
  return [PSCustomObject]@{
    Utilization = [int]$parts[0]
    MemoryUsed = [int]$parts[1]
    MemoryTotal = [int]$parts[2]
  }
}

function Get-TrainingProcess {
  Get-CimInstance Win32_Process |
    Where-Object {
      $_.Name -eq "python.exe" -and $_.CommandLine -match "full_lora_e3_resumable|train_qwen_two_round_lora.py"
    } |
    Select-Object -First 1
}

while ($true) {
  $proc = Get-TrainingProcess
  $resume = Get-ResumeInfo -PythonExePath $PythonExe -ResumeStatePath $resumePath
  $latest = Get-LatestTrainLog -StdoutFile $stdoutPath
  $gpu = Get-GpuInfo

  $completedSteps = 0
  $epochDisplay = "not-started"
  $stepDisplay = "-"
  $lossDisplay = "-"
  if ($resume -ne $null) {
    $completedSteps = ($resume.epoch_index * $stepsPerEpoch) + $resume.completed_steps_in_epoch
    $epochDisplay = "{0}/{1}" -f ($resume.epoch_index + 1), $Epochs
  }
  if ($latest -ne $null) {
    $epochDisplay = "{0}/{1}" -f $latest.epoch, $Epochs
    $stepDisplay = $latest.step
    $lossDisplay = ("{0:N4}" -f [double]$latest.loss)
  }

  $percent = 0
  if ($totalSteps -gt 0) {
    $percent = [Math]::Min(100, [Math]::Round(($completedSteps / $totalSteps) * 100, 2))
  }

  $status = if ($proc) { "running" } elseif ($resume) { "stopped-with-checkpoint" } else { "waiting" }
  if (-not $proc -and $completedSteps -ge $totalSteps -and $totalSteps -gt 0) {
    $status = "finished"
    $percent = 100
  }

  $gpuText = if ($gpu) {
    "GPU {0}% | VRAM {1}/{2} MB" -f $gpu.Utilization, $gpu.MemoryUsed, $gpu.MemoryTotal
  } else {
    "GPU N/A"
  }

  Write-Progress `
    -Activity "Qwen LoRA Training" `
    -Status ("{0} | epoch {1} | step {2} | loss {3}" -f $status, $epochDisplay, $stepDisplay, $lossDisplay) `
    -PercentComplete $percent

  Clear-Host
  Write-Host "Qwen LoRA Training Monitor"
  Write-Host ("status      : {0}" -f $status)
  Write-Host ("progress    : {0}% ({1}/{2} steps)" -f $percent, $completedSteps, $totalSteps)
  Write-Host ("epoch       : {0}" -f $epochDisplay)
  Write-Host ("latest step : {0}" -f $stepDisplay)
  Write-Host ("latest loss : {0}" -f $lossDisplay)
  if ($proc) {
    Write-Host ("process     : PID {0}" -f $proc.ProcessId)
  } else {
    Write-Host "process     : not running"
  } 
  Write-Host ("checkpoint  : {0}" -f $(if (Test-Path $resumePath) { $resumePath } else { "not found" }))
  Write-Host ("logs        : {0}" -f $stdoutPath)
  Write-Host ("stderr      : {0}" -f $stderrPath)
  Write-Host ("gpu         : {0}" -f $gpuText)

  if ($Once) {
    break
  }
  Start-Sleep -Seconds $RefreshSeconds
}
