$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$PythonExe = "C:\Users\10084\anaconda3\envs\pytorch\python.exe"
$SummaryPython = "C:\Users\10084\anaconda3\python.exe"
$BuilderScript = Join-Path $ProjectRoot "experiments\build_two_round_mixed_trajectory_dataset.py"
$OutDir = Join-Path $ProjectRoot "outputs\mixed_two_round_full_2026-06-10"
$TrajPath = Join-Path $OutDir "trajectories.jsonl"

$KvasirRoot = "C:\Users\10084\Desktop\skill-sam-agent\data\kvasir_seg_raw\Kvasir-SEG"
$IsicRoot = "C:\Users\10084\Desktop\skill-sam-agent\data\isic_full_20260523_raw"
$VocRoot = "C:\Users\10084\Desktop\skill-sam-agent\data\voc_aug500"

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

function Get-ImageCount([string]$DatasetName) {
    $code = @"
from pathlib import Path
import json
import sys
path = Path(sys.argv[1])
dataset = sys.argv[2]
seen = set()
if path.exists():
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get('dataset_name') == dataset:
                seen.add(row.get('image_id'))
print(len(seen))
"@
    $value = & $SummaryPython -c $code $TrajPath $DatasetName
    return [int]$value
}

function Invoke-DatasetResume(
    [string]$DatasetName,
    [int]$TargetCount,
    [int]$ChunkSize,
    [string[]]$ExtraArgs
) {
    $start = Get-ImageCount $DatasetName
    Write-Host "[$DatasetName] current_image_count=$start target=$TargetCount"
    while ($start -lt $TargetCount) {
        $count = [Math]::Min($ChunkSize, $TargetCount - $start)
        Write-Host "[$DatasetName] chunk start=$start count=$count"
        $args = @(
            $BuilderScript,
            "--dataset-type", $DatasetName,
            "--max-samples", "$count",
            "--start-index", "$start",
            "--device", "cuda",
            "--visualize-count", "0",
            "--resume",
            "--gc-interval", "1",
            "--out-dir", $OutDir
        ) + $ExtraArgs
        & $PythonExe @args
        if ($LASTEXITCODE -ne 0) {
            throw "Builder failed for dataset=$DatasetName start=$start count=$count exit=$LASTEXITCODE"
        }
        $start = Get-ImageCount $DatasetName
        Write-Host "[$DatasetName] advanced_to=$start"
    }
}

Invoke-DatasetResume "kvasir" 1000 20 @("--kvasir-root", $KvasirRoot)
Invoke-DatasetResume "voc" 500 25 @("--voc-root", $VocRoot)
Invoke-DatasetResume "isic_raw" 1000 10 @("--isic-root", $IsicRoot, "--sam-cpu-fallback-max-side", "4096")

$manifestCode = @"
import json
from collections import Counter
from pathlib import Path
base = Path(sys.argv[1])
traj_path = base / 'trajectories.jsonl'
rows = []
if traj_path.exists():
    with traj_path.open('r', encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
dataset_counts = Counter(row.get('dataset_name', '') for row in rows)
image_counts = {name: len({row.get('image_id', '') for row in rows if row.get('dataset_name', '') == name}) for name in dataset_counts}
manifest = {
    'dataset_name': 'mixed_two_round_trajectory_dataset',
    'version': 1,
    'datasets': ['kvasir', 'isic_raw', 'voc'],
    'image_counts': image_counts,
    'trajectory_count': len(rows),
    'visualize_count': 0,
}
(base / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
print(json.dumps(manifest, ensure_ascii=False))
"@

& $SummaryPython -c $manifestCode $OutDir
