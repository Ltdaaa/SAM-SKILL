$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
$stdoutLog = Join-Path $projectRoot "outputs\qwen7b_download\stdout.log"
$stderrLog = Join-Path $projectRoot "outputs\qwen7b_download\stderr.log"
$modelDir = Join-Path $projectRoot "models\qwen\Qwen2.5-7B-Instruct"

while ($true) {
    Clear-Host
    Write-Host "Qwen download monitor" -ForegroundColor Cyan
    Write-Host "time: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
    Write-Host ""

    if (Test-Path $modelDir) {
        $files = Get-ChildItem $modelDir -File -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -like "model-*.safetensors" } |
            Select-Object Name, Length, LastWriteTime
        if ($files) {
            Write-Host "Shard files:" -ForegroundColor Yellow
            $files | Format-Table -AutoSize | Out-String | Write-Host
        } else {
            Write-Host "Shard files: none yet"
        }
    }

    if (Test-Path $stdoutLog) {
        Write-Host "stdout tail:" -ForegroundColor Green
        Get-Content -Tail 12 $stdoutLog
    } else {
        Write-Host "stdout tail: log not found"
    }

    Write-Host ""
    if (Test-Path $stderrLog) {
        Write-Host "stderr tail:" -ForegroundColor Magenta
        Get-Content -Tail 8 $stderrLog
    } else {
        Write-Host "stderr tail: log not found"
    }

    Start-Sleep -Seconds 5
}
