# Registers the Windows scheduled task "MDA submit 1105": runs scripts\submit_1105.ps1 once at 03:02 on 2026-11-05
# (just after Kaggle's daily reset). It submits v30cf, v31sat, probe_fc, probe_ms (1 daily slot kept spare).
# Uses schtasks.exe + an XML definition because the ScheduledTasks cmdlets (New-ScheduledTaskAction etc.) fail on this
# machine with "Invalid class" (their WMI provider is broken); schtasks talks to the Task Scheduler directly.
# Run it yourself:  powershell -NoProfile -ExecutionPolicy Bypass -File scripts/schedule_1105.ps1
# Remove it:        schtasks /delete /tn "MDA submit 1105" /f
$root = "D:\Madinah Ethical AI Competition"
$name = "MDA submit 1105"
$xmlPath = Join-Path $root "logs\schedule_1105_task.xml"
$xml = @"
<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <RegistrationInfo>
    <Description>MDA Kaggle submission batch: v30cf, v31sat, probe_fc, probe_ms at 03:02 on 2026-11-05</Description>
  </RegistrationInfo>
  <Triggers>
    <TimeTrigger>
      <StartBoundary>2026-11-05T03:02:00</StartBoundary>
      <Enabled>true</Enabled>
    </TimeTrigger>
  </Triggers>
  <Principals>
    <Principal id="Author">
      <LogonType>InteractiveToken</LogonType>
      <RunLevel>LeastPrivilege</RunLevel>
    </Principal>
  </Principals>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <AllowHardTerminate>true</AllowHardTerminate>
    <StartWhenAvailable>true</StartWhenAvailable>
    <RunOnlyIfNetworkAvailable>false</RunOnlyIfNetworkAvailable>
    <IdleSettings>
      <StopOnIdleEnd>false</StopOnIdleEnd>
      <RestartOnIdle>false</RestartOnIdle>
    </IdleSettings>
    <AllowStartOnDemand>true</AllowStartOnDemand>
    <Enabled>true</Enabled>
    <Hidden>false</Hidden>
    <RunOnlyIfIdle>false</RunOnlyIfIdle>
    <WakeToRun>true</WakeToRun>
    <ExecutionTimeLimit>PT1H</ExecutionTimeLimit>
    <Priority>7</Priority>
  </Settings>
  <Actions Context="Author">
    <Exec>
      <Command>powershell.exe</Command>
      <Arguments>-NoProfile -ExecutionPolicy Bypass -File "$root\scripts\submit_1105.ps1"</Arguments>
      <WorkingDirectory>$root</WorkingDirectory>
    </Exec>
  </Actions>
</Task>
"@
New-Item -ItemType Directory -Force (Join-Path $root "logs") | Out-Null
$xml | Out-File $xmlPath -Encoding Unicode
& schtasks /create /tn $name /xml $xmlPath /f
if ($LASTEXITCODE -ne 0) { throw "schtasks /create failed with exit code $LASTEXITCODE" }
& schtasks /query /tn $name /fo LIST /v | Select-String "Next Run Time|Run As User|Task To Run|Status"
