# Registers the Windows scheduled task "MDA submit 1107": runs scripts\submit_1107.ps1 once at 03:02 on 2026-11-07
# (just after Kaggle's daily reset). Same recipe as schedule_1106.ps1 (schtasks.exe + XML; the ScheduledTasks cmdlets
# fail on this machine with "Invalid class").
# Run it yourself:  powershell -NoProfile -ExecutionPolicy Bypass -File scripts/schedule_1107.ps1
# Remove it:        schtasks /delete /tn "MDA submit 1107" /f
$root = "D:\Madinah Ethical AI Competition"
$name = "MDA submit 1107"
$xmlPath = Join-Path $root "logs\schedule_1107_task.xml"
$xml = @"
<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <RegistrationInfo>
    <Description>MDA Kaggle batch (v38gpool + 4 forecast probes) at 03:02 on 2026-11-07</Description>
  </RegistrationInfo>
  <Triggers>
    <TimeTrigger>
      <StartBoundary>2026-11-07T03:02:00</StartBoundary>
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
      <Arguments>-NoProfile -ExecutionPolicy Bypass -File "$root\scripts\submit_1107.ps1"</Arguments>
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
