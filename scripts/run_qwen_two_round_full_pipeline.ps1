$ErrorActionPreference = "Stop"

$projectRoot = "C:\Users\10084\Desktop\skill-guard_xin\instruction_focus_sam"
$python = "C:\Users\10084\anaconda3\envs\pytorch\python.exe"
$dateTag = "2026-06-12"

$trajectoryDir = Join-Path $projectRoot "outputs\mixed_two_round_full_2026-06-10"
$sftOutDir = Join-Path $projectRoot "outputs\qwen_two_round_sft_full_$dateTag"
$trainOutDir = Join-Path $projectRoot "outputs\qwen_two_round_lora_full_$dateTag"
$evalOutDir = Join-Path $projectRoot "outputs\qwen_two_round_eval_full_$dateTag"
$logDir = Join-Path $projectRoot "outputs\qwen_two_round_pipeline_logs_$dateTag"
$projectorPath = Join-Path $projectRoot "outputs\kvasir_alignment_training\train1000_v2_sparse_area_minmax\clip_to_dino_projector.npz"
$adapterName = "full_lora_e1"

New-Item -ItemType Directory -Force -Path $logDir | Out-Null
foreach ($path in @($sftOutDir, $evalOutDir, (Join-Path $trainOutDir $adapterName))) {
  if (Test-Path $path) {
    Remove-Item $path -Recurse -Force
  }
}

$exportStd = Join-Path $logDir "export.stdout.log"
$exportErr = Join-Path $logDir "export.stderr.log"
$trainStd = Join-Path $logDir "train.stdout.log"
$trainErr = Join-Path $logDir "train.stderr.log"
$evalStd = Join-Path $logDir "eval.stdout.log"
$evalErr = Join-Path $logDir "eval.stderr.log"
$statusPath = Join-Path $logDir "status.txt"

Set-Location $projectRoot

"[$(Get-Date -Format s)] export:start" | Tee-Object -FilePath $statusPath -Append
& $python experiments\export_qwen_two_round_sft_dataset.py `
  --trajectory-dir $trajectoryDir `
  --out-dir $sftOutDir `
  1>> $exportStd 2>> $exportErr
if ($LASTEXITCODE -ne 0) {
  "[$(Get-Date -Format s)] export:failed:$LASTEXITCODE" | Tee-Object -FilePath $statusPath -Append
  exit $LASTEXITCODE
}
"[$(Get-Date -Format s)] export:done" | Tee-Object -FilePath $statusPath -Append

"[$(Get-Date -Format s)] train:start" | Tee-Object -FilePath $statusPath -Append
& $python experiments\train_qwen_two_round_lora.py `
  --dataset-dir $sftOutDir `
  --out-dir $trainOutDir `
  --device cuda `
  --epochs 1 `
  --batch-size 1 `
  --gradient-accumulation 8 `
  --learning-rate 2e-4 `
  --max-length 384 `
  --log-every 50 `
  --save-name $adapterName `
  1>> $trainStd 2>> $trainErr
if ($LASTEXITCODE -ne 0) {
  "[$(Get-Date -Format s)] train:failed:$LASTEXITCODE" | Tee-Object -FilePath $statusPath -Append
  exit $LASTEXITCODE
}
"[$(Get-Date -Format s)] train:done" | Tee-Object -FilePath $statusPath -Append

"[$(Get-Date -Format s)] eval:start" | Tee-Object -FilePath $statusPath -Append
& $python experiments\run_qwen_two_round_evaluation.py `
  --datasets kvasir isic_raw voc `
  --device cuda `
  --qwen-device cpu `
  --qwen-adapter-path (Join-Path $trainOutDir $adapterName) `
  --projector-path $projectorPath `
  --kvasir-max-samples 1000 `
  --isic-max-samples 1000 `
  --voc-max-samples 500 `
  --visualize-count 0 `
  --out-dir $evalOutDir `
  1>> $evalStd 2>> $evalErr
if ($LASTEXITCODE -ne 0) {
  "[$(Get-Date -Format s)] eval:failed:$LASTEXITCODE" | Tee-Object -FilePath $statusPath -Append
  exit $LASTEXITCODE
}
"[$(Get-Date -Format s)] eval:done" | Tee-Object -FilePath $statusPath -Append
