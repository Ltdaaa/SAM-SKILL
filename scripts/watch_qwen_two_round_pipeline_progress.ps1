$ErrorActionPreference = "Stop"

$statusPath = "C:\Users\10084\Desktop\skill-guard_xin\instruction_focus_sam\outputs\qwen_two_round_pipeline_logs_2026-06-12\status.txt"

function Get-StageInfo {
  param(
    [string]$statusText,
    [int]$tick
  )

  if ($statusText -match "export:done" -and $statusText -match "train:done" -and $statusText -match "eval:done") {
    return @{ Stage = "done"; Percent = 100; Status = "done" }
  }
  if ($statusText -match "eval:start") {
    return @{ Stage = "eval"; Percent = 67 + ($tick % 28); Status = "evaluating" }
  }
  if ($statusText -match "train:start") {
    return @{ Stage = "train"; Percent = 34 + ($tick % 28); Status = "training" }
  }
  if ($statusText -match "export:start") {
    return @{ Stage = "export"; Percent = 1 + ($tick % 28); Status = "exporting" }
  }
  return @{ Stage = "wait"; Percent = 0; Status = "waiting" }
}

$tick = 0
while ($true) {
  $statusText = ""
  if (Test-Path $statusPath) {
    $statusText = Get-Content $statusPath -Raw
  }

  $stageInfo = Get-StageInfo -statusText $statusText -tick $tick
  Write-Progress `
    -Activity "Qwen Two-Round Pipeline" `
    -Status $stageInfo.Status `
    -PercentComplete $stageInfo.Percent

  if ($stageInfo.Stage -eq "done") {
    break
  }

  $tick += 1
  Start-Sleep -Seconds 1
}

Write-Host "Pipeline done."
