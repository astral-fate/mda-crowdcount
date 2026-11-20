# Submits v67s10final right after the Kaggle daily reset on 2026-11-20 (00:00 UTC = 03:00 Madinah).
# Run by the Windows scheduled task "MDA submit 1120"; log: logs\submit_1120.log. Approved by the user 2026-11-20 01:46.
$root = "D:\Madinah Ethical AI Competition"
Set-Location $root
$log = Join-Path $root "logs\submit_1120.log"
"=== start $(Get-Date -Format o)" | Out-File $log -Append -Encoding utf8
foreach ($v in "v67s10final") {
    "--- $v $(Get-Date -Format o)" | Out-File $log -Append -Encoding utf8
    & python run.py submit --config "configs\$v.yaml" *>&1 | Select-Object -Last 3 | Out-File $log -Append -Encoding utf8
    Start-Sleep -Seconds 20
}
Start-Sleep -Seconds 90
"--- scores $(Get-Date -Format o)" | Out-File $log -Append -Encoding utf8
foreach ($line in Get-Content (Join-Path $root ".env")) {
    $k, $val = $line -split "=", 2
    if ($k -in "KAGGLE_API_TOKEN", "KAGGLE_COMPETITION") { Set-Item "env:$($k.Trim())" $val.Trim() }
}
& kaggle competitions submissions -c $env:KAGGLE_COMPETITION *>&1 | Select-Object -First 6 | Out-File $log -Append -Encoding utf8
"=== done $(Get-Date -Format o)" | Out-File $log -Append -Encoding utf8
