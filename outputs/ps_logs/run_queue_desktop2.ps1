# Post-submission items 4 and 6 moved from laptop to desktop (laptop fan noise). Run from the desktop repo root.
# 12 training runs x about 5 min + robustness check about 5 min = about 65 min
$ErrorActionPreference = "Continue"
$py = ".\.venv\Scripts\python.exe"
New-Item -ItemType Directory -Force outputs\ps_logs | Out-Null
$cfgs = "ps_full_rot", "ps_full_rot_s43", "ps_full_rot_s44", "ps_full_gray", "ps_full_gray_s43", "ps_full_gray_s44",
        "ps_scratch_s43", "ps_scratch_s44", "ps_scratch_s45", "ps_scratch_s46", "ps_full_s45", "ps_full_s46"
foreach ($c in $cfgs) {
    Write-Host "[$(Get-Date -Format HH:mm:ss)] start $c"
    & $py -m scripts.train --config "configs\$c.json" *> "outputs\ps_logs\$c.desktop.log"
    Write-Host "[$(Get-Date -Format HH:mm:ss)] done $c (exit $LASTEXITCODE)"
}
# Robustness check for the 6 rot / gray runs (seed order 42, 43, 44 within each setting)
$rot  = Get-ChildItem outputs\runs -Directory | Where-Object { $_.Name -match "_ps_full_rot(_s4[34])?_desktop$" }  | Sort-Object Name | ForEach-Object { "outputs\runs\" + $_.Name }
$gray = Get-ChildItem outputs\runs -Directory | Where-Object { $_.Name -match "_ps_full_gray(_s4[34])?_desktop$" } | Sort-Object Name | ForEach-Object { "outputs\runs\" + $_.Name }
Write-Host "[$(Get-Date -Format HH:mm:ss)] start robustness ($($rot.Count) rot, $($gray.Count) gray)"
& $py -m scripts.robustness_check --runs $rot --out outputs\analysis\ps_robust_rot_desktop *> outputs\ps_logs\ps_robust_rot_desktop.log
& $py -m scripts.robustness_check --runs $gray --out outputs\analysis\ps_robust_gray_desktop *> outputs\ps_logs\ps_robust_gray_desktop.log
Write-Host "[$(Get-Date -Format HH:mm:ss)] done robustness (exit $LASTEXITCODE)"
Write-Host "ALL_DONE"
