# Submits the five v23 files right after the Kaggle daily reset (00:00 UTC = 03:00 local), authorised by the user on
# 2026-11-03. Run by the Windows scheduled task "MDA submit v23"; log: logs\submit_v23.log
$root = "D:\Madinah Ethical AI Competition"
Set-Location $root
$log = Join-Path $root "logs\submit_v23.log"
"=== start $(Get-Date -Format o)" | Out-File $log -Append -Encoding utf8
# 2026-11-04 00:50: user changed the batch to 4 files (2 forecast probes + 2 newer candidates), keeping 1 daily slot spare
foreach ($v in "v23a", "v23c", "v27ms", "v26") {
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
& kaggle competitions submissions -c $env:KAGGLE_COMPETITION *>&1 | Select-Object -First 8 | Out-File $log -Append -Encoding utf8
"=== done $(Get-Date -Format o)" | Out-File $log -Append -Encoding utf8
