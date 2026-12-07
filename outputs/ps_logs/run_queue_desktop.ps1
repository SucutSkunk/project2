# 사후 5 (epoch 50, 3 seed) + 사후 3 (최종 체크포인트 Grad-CAM). 데스크탑 저장소 루트에서 실행.
# 예상: 학습 3 run x 약 8분 + Grad-CAM 1분 = 약 25분
$ErrorActionPreference = "Continue"
$py = ".\.venv\Scripts\python.exe"
New-Item -ItemType Directory -Force outputs\ps_logs | Out-Null
$final = "outputs\runs\20261204-112616_transfer_full_desktop"
if (-not (Test-Path "$final\best.pt")) { Write-Host "Final checkpoint missing: $final\best.pt"; exit 1 }
foreach ($c in "ps_full_ep50", "ps_full_ep50_s43", "ps_full_ep50_s44") {
    Write-Host "[$(Get-Date -Format HH:mm:ss)] start $c"
    & $py -m scripts.train --config "configs\$c.json" *> "outputs\ps_logs\$c.log"
    Write-Host "[$(Get-Date -Format HH:mm:ss)] done $c (exit $LASTEXITCODE)"
}
Write-Host "[$(Get-Date -Format HH:mm:ss)] start gradcam"
& $py -m scripts.gradcam --run $final --n 20 --tag ps_gradcam_final *> "outputs\ps_logs\ps_gradcam_final.log"
Write-Host "[$(Get-Date -Format HH:mm:ss)] done gradcam (exit $LASTEXITCODE)"
Write-Host "ALL_DONE"
