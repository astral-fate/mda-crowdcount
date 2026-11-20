# Submits the 2026-11-07 batch right after the Kaggle daily reset (00:00 UTC = 03:00 local). Edit the list below if the
# user changes the batch. Run by the Windows scheduled task "MDA submit 1107"; log: logs\submit_1107.log.
# Batch = v38gpool (candidate: Friday hidden G from the pooled TabPFN model) + 4 measurement probes (never finals):
# forecasters alone on Friday (TabPFN v2, fine-tuned Chronos, GBM, zero-shot mean). Reading: scripts/build_fc_probes.py.
$root = "D:\Madinah Ethical AI Competition"
Set-Location $root
$log = Join-Path $root "logs\submit_1107.log"
"=== start $(Get-Date -Format o)" | Out-File $log -Append -Encoding utf8
foreach ($v in "v38gpool", "probe_fc_tab", "probe_fc_chft", "probe_fc_gbm", "probe_fc_zs") {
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
& kaggle competitions submissions -c $env:KAGGLE_COMPETITION *>&1 | Select-Object -First 10 | Out-File $log -Append -Encoding utf8
"=== done $(Get-Date -Format o)" | Out-File $log -Append -Encoding utf8
