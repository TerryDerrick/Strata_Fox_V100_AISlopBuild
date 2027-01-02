<#
.SYNOPSIS
  Starts run_bm.ps1 detached (unattended mode) and returns at once. The driving model runs this, then unloads itself.

.DESCRIPTION
  Takes the same parameters as run_bm.ps1 and passes them through, plus -Unattended and a fixed -Stamp, so the out folders
  are known before the runner starts. The runner is created through WMI (Win32_Process.Create), so it is not a child of the
  caller and not in the caller's job object: it survives the driver exiting or unloading. If WMI is not available it falls
  back to Start-Process (a normal detached process).

  Writes <out root>\<stamp>-v100-bigmodels-runner\runner.json: launcher PID, runner PID, start time, the log paths and the
  command line. The runner writes runner-done.json in the same folder when it ends, then starts the reload command.

  -DryRun prints the launch command and runs run_bm.ps1 -DryRun -Unattended in this window (nothing is launched).

.EXAMPLE
  powershell -NoProfile -File tools\fork\v100_bm\start_bm.ps1 -Run A,B,C,D
.EXAMPLE
  powershell -NoProfile -File tools\fork\v100_bm\start_bm.ps1 -Run D          # batch 2 only
.EXAMPLE
  powershell -NoProfile -File tools\fork\v100_bm\start_bm.ps1 -Run A,C -Phase all -DryRun -Models tools\fork\v100_bm\models.example.psd1
#>
[CmdletBinding()]
param(
    [string[]]$Run = @('A', 'B', 'C', 'D'),
    [string[]]$Phase = @('all'),
    [string]$Models = '',
    [string]$Out = '',
    [string[]]$Only = @(),
    [string[]]$Skip = @(),
    [switch]$Force,
    [switch]$RetryFailed,
    [switch]$DryRun,
    [int]$IdleMiB = 1024,
    [int]$IdleRamGiB = 120,
    [int]$IdleWaitMin = 60,
    [int]$Jobs = 8,
    [string]$CudaRoot = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8',
    [string]$VcVars = 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat',
    [string]$LockClocks = 'on',
    [switch]$AllowDownload,
    [switch]$SharedOnly,
    [double]$MaxHours = 12,
    [string]$ReloadCommand = '',
    [string]$Stamp = ''
)
$ErrorActionPreference = 'Stop'

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
$RunBm = Join-Path $PSScriptRoot 'run_bm.ps1'
if ($Stamp -eq '') { $Stamp = (Get-Date).ToString('yyyy-MM-dd') }
if ($Out -eq '') { $OutRoot = Join-Path $RepoRoot 'docs\bench-results' }
else { if ([IO.Path]::IsPathRooted($Out)) { $OutRoot = $Out } else { $OutRoot = Join-Path $RepoRoot $Out } }
$RunnerDir = Join-Path $OutRoot "$Stamp-v100-bigmodels-runner"
if ($Models -ne '' -and -not [IO.Path]::IsPathRooted($Models)) {
    # the detached runner starts in the repo root: make a relative models path absolute from the caller's folder, else the repo root
    $cand = Join-Path (Get-Location).Path $Models
    if (Test-Path $cand) { $Models = (Resolve-Path $cand).Path } else { $Models = Join-Path $RepoRoot $Models }
}

function Quote-Arg([string]$a) {
    if ($a -eq '') { return '""' }
    if ($a -notmatch '[\s"]') { return $a }
    return '"' + ($a -replace '(\\*)"', '$1$1\"' -replace '(\\+)$', '$1$1') + '"'
}

# pass-through: every parameter the caller set (the defaults of this script are the unattended defaults)
$pass = [ordered]@{}
foreach ($k in $PSBoundParameters.Keys) { if ($k -ne 'DryRun') { $pass[$k] = $PSBoundParameters[$k] } }
foreach ($k in 'IdleWaitMin', 'Jobs') { if (-not $pass.Contains($k)) { $pass[$k] = (Get-Variable $k -ValueOnly) } }
if ($pass.Contains('Models')) { $pass['Models'] = $Models }
$pass['Stamp'] = $Stamp
$argv = @()
foreach ($k in $pass.Keys) {
    $v = $pass[$k]
    if ($v -is [System.Management.Automation.SwitchParameter]) { if ($v.IsPresent) { $argv += "-$k" }; continue }
    if ($v -is [array]) { $argv += "-$k"; $argv += (Quote-Arg (($v | ForEach-Object { [string]$_ }) -join ',')); continue }
    $argv += "-$k"; $argv += (Quote-Arg ([string]$v))
}
$argv += '-Unattended'
$cmdLine = "powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File $(Quote-Arg $RunBm) $($argv -join ' ')"

if ($DryRun) {
    Write-Host "start_bm: DRY RUN. Would create $RunnerDir\runner.json and launch, detached (WMI Win32_Process.Create, cwd $RepoRoot):"
    Write-Host "  $cmdLine"
    Write-Host ''
    $splat = @{}
    foreach ($k in $pass.Keys) { $splat[$k] = $pass[$k] }
    & $RunBm @splat -Unattended -DryRun
    exit $LASTEXITCODE
}

New-Item -ItemType Directory -Force $RunnerDir | Out-Null
$runnerPid = 0; $method = ''
try {
    $r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $cmdLine; CurrentDirectory = $RepoRoot }
    if ($r.ReturnValue -ne 0) { throw "Win32_Process.Create returned $($r.ReturnValue)" }
    $runnerPid = [int]$r.ProcessId; $method = 'wmi'
}
catch {
    Write-Warning "WMI launch failed ($($_.Exception.Message)); falling back to Start-Process"
    $p = Start-Process powershell.exe -ArgumentList ("-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File $(Quote-Arg $RunBm) $($argv -join ' ')") -WorkingDirectory $RepoRoot -WindowStyle Hidden -PassThru
    $runnerPid = $p.Id; $method = 'start-process'
}
$info = [ordered]@{
    launcherPid  = $PID
    runnerPid    = $runnerPid
    launchMethod = $method
    startTime    = (Get-Date).ToString('s')
    stamp        = $Stamp
    runnerDir    = $RunnerDir
    log          = (Join-Path $RunnerDir 'runner.log')
    consoleLog   = (Join-Path $RunnerDir 'runner-console.log')
    doneFile     = (Join-Path $RunnerDir 'runner-done.json')
    runDirs      = @($Run | ForEach-Object { $_ -split '[,;\s]+' } | Where-Object { $_ -ne '' } | ForEach-Object { Join-Path $OutRoot "$Stamp-v100-bigmodels-run$($_.ToUpperInvariant())" })
    commandLine  = $cmdLine
}
($info | ConvertTo-Json -Depth 4) | Set-Content -Path (Join-Path $RunnerDir 'runner.json') -Encoding UTF8
Write-Host "start_bm: runner started (pid $runnerPid, $method). Wrote $(Join-Path $RunnerDir 'runner.json')"
Write-Host "  log:  $($info.log)"
Write-Host "  done: $($info.doneFile) (written at the end, then the reload command runs)"
exit 0
