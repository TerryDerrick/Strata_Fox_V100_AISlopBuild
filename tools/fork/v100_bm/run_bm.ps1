<#
.SYNOPSIS
  Unattended test runner for the V100 BigModels runs A, B, C and D (docs/v100-bigmodels/*.md).

.DESCRIPTION
  Every command comes from the six area guides, the three batch-2 guides (Run D: batch2-core.md, batch2-ling32.md,
  batch2-dsv41-ncx.md, plus EXTERNAL_COMPARISON.md "Start here" item 10) and README.md in docs/v100-bigmodels. The step table below is data:
  one entry per step, with its run, area, phase, needs, env, commands, output file, pass rule and memory needs.

  Flow (every mode):
    pass 1 (shared)  the build phase, then the correctness steps that fit next to the driving model (free VRAM / RAM
                     checked before each one). Correctness steps that do not fit are deferred.
    idle wait        only if steps are left that need the card: other GPU processes <= -IdleMiB and free RAM >=
                     -IdleRamGiB, polled every 30 s for up to -IdleWaitMin minutes (0 = one check).
    pass 2           the deferred correctness steps, then the bench phase (clocks locked), then the model phase.
                     If the card never became idle, every step that needs it is SKIPPED with the reason.
    finally          clocks reset, SUMMARY.md + summary.json per run, runner-done.json, then the reload command
                     (with -Unattended, or when -ReloadCommand is given).

  Windows PowerShell 5.1. Run from anywhere; the repo root is resolved from $PSScriptRoot.
  Lists (-Run, -Phase, -Only, -Skip) accept commas: -Run A,B works with -File too.
  -LockClocks takes on/off (a [switch] cannot be turned off through powershell -File on 5.1).

.EXAMPLE
  powershell -NoProfile -File tools\fork\v100_bm\run_bm.ps1 -Run A,B,C,D -Phase all -DryRun -Models tools\fork\v100_bm\models.example.psd1
.EXAMPLE
  powershell -NoProfile -File tools\fork\v100_bm\run_bm.ps1 -Run D -Phase all -DryRun -Models tools\fork\v100_bm\models.example.psd1   # batch 2 only
.EXAMPLE
  powershell -NoProfile -File tools\fork\v100_bm\run_bm.ps1 -SharedOnly
.EXAMPLE
  powershell -NoProfile -File tools\fork\v100_bm\start_bm.ps1 -Run A,C      # the driver's path: detached, then unload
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
    [int]$IdleWaitMin = 0,
    [int]$Jobs = 12,
    [string]$CudaRoot = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8',
    [string]$VcVars = 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat',
    [string]$LockClocks = 'on',
    [switch]$AllowDownload,
    [switch]$SharedOnly,
    [switch]$Unattended,
    [double]$MaxHours = 12,
    [string]$ReloadCommand = '',
    [string]$Stamp = ''
)

$ErrorActionPreference = 'Continue'
Set-StrictMode -Off

# ------------------------------------------------------------------------------------------------------------------
# Parameters, modes, paths
# ------------------------------------------------------------------------------------------------------------------
function Split-List([object[]]$a) {
    $r = @()
    foreach ($x in $a) { foreach ($y in ([string]$x -split '[,;\s]+')) { if ($y -ne '') { $r += $y } } }
    return $r
}
function PathJoin([string]$a, [string]$b) { return [IO.Path]::Combine($a, $b) }
$Run = @(Split-List $Run | ForEach-Object { $_.ToUpperInvariant() })
$Phase = @(Split-List $Phase | ForEach-Object { $_.ToLowerInvariant() })
$Only = @(Split-List $Only)
$Skip = @(Split-List $Skip)
if ($Phase -contains 'all') { $Phase = @('build', 'correct', 'bench', 'model') }
foreach ($p in $Phase) { if (@('build', 'correct', 'bench', 'model') -notcontains $p) { throw "unknown phase '$p' (build, correct, bench, model, all)" } }
foreach ($r in $Run) { if (@('A', 'B', 'C', 'D') -notcontains $r) { throw "unknown run '$r' (A, B, C, D)" } }

if (-not $PSBoundParameters.ContainsKey('IdleWaitMin')) { if ($Unattended) { $IdleWaitMin = 60 } }
if (-not $PSBoundParameters.ContainsKey('Jobs')) { if ($SharedOnly -or $Unattended) { $Jobs = 8 } }
$LockOn = @('on', 'true', '1', 'yes', '$true') -contains $LockClocks.ToLowerInvariant()

$RepoRoot = (Resolve-Path (PathJoin $PSScriptRoot '..\..\..')).Path
Set-Location $RepoRoot
[Environment]::CurrentDirectory = $RepoRoot

if ($Stamp -eq '') { $Stamp = (Get-Date).ToString('yyyy-MM-dd') }
if ($Out -eq '') { $OutRoot = PathJoin $RepoRoot 'docs\bench-results' }
else { if ([IO.Path]::IsPathRooted($Out)) { $OutRoot = $Out } else { $OutRoot = PathJoin $RepoRoot $Out } }
$RunnerDir = PathJoin $OutRoot "$Stamp-v100-bigmodels-runner"
$InputsDir = PathJoin $RunnerDir 'inputs'
$BuildLogDir = PathJoin $RunnerDir 'build'
$RunnerLog = PathJoin $RunnerDir 'runner.log'
$StartTime = Get-Date
$Deadline = $StartTime.AddHours($MaxHours)

# Shared-mode budget (the driving model holds ~30 of 32 GB VRAM and ~150 of 192 GB RAM). Used only to label the plan.
$SharedBudgetMiB = 1400
$SharedBudgetRamGiB = 30

function RunDir([string]$r) { return (PathJoin $OutRoot "$Stamp-v100-bigmodels-run$r") }
function AD([string]$r, [string]$area) { return (PathJoin (RunDir $r) $area) }
function RepoPath([string]$p) { return (PathJoin $RepoRoot $p) }

# ------------------------------------------------------------------------------------------------------------------
# Models file
# ------------------------------------------------------------------------------------------------------------------
if ($Models -eq '') {
    $cand = PathJoin $PSScriptRoot 'models.psd1'
    if (Test-Path $cand) { $Models = $cand }
}
$ModelsPath = ''
$ModelKeys = @{}
if ($Models -ne '') {
    if (Test-Path $Models) { $ModelsPath = (Resolve-Path $Models).Path }
    elseif (Test-Path (PathJoin $RepoRoot $Models)) { $ModelsPath = (Resolve-Path (PathJoin $RepoRoot $Models)).Path }
    else { throw "models file not found: $Models" }
    $data = Import-PowerShellDataFile -Path $ModelsPath
    foreach ($k in $data.Keys) { $ModelKeys[$k] = $data[$k] }
}
function KV([string]$name) {
    if (-not $ModelKeys.ContainsKey($name)) { return $null }
    $v = $ModelKeys[$name]
    if ($null -eq $v) { return $null }
    if ($v -is [array]) { if ($v.Count -eq 0) { return $null } else { return , $v } }
    if ([string]$v -eq '') { return $null }
    return $v
}
function KS([string]$name) {
    $v = KV $name
    if ($null -eq $v) { return "<$name>" }
    if ($v -is [array]) { return ($v -join ' ') }
    return [string]$v
}
# ds-official's derived names, as the guide sets them from $M
if ($null -ne (KV 'DsOfficialM')) {
    if ($null -eq (KV 'DsOfficialOFF')) { $ModelKeys['DsOfficialOFF'] = (PathJoin (KV 'DsOfficialM') 'official') }
    if ($null -eq (KV 'DsOfficialGG')) { $ModelKeys['DsOfficialGG'] = (PathJoin (KV 'DsOfficialM') 'DeepSeek-V4.1-Flash-1214-Official-FP8.gguf') }
}
if ($null -ne (KV 'DsOfficialOFF')) {
    if ($null -eq (KV 'DsOfficialEG')) {
        $o = KV 'DsOfficialOFF'
        $ModelKeys['DsOfficialEG'] = "$o\model-00047-of-00048.safetensors,$o\model-00048-of-00048.safetensors"
    }
}
$rc = $ReloadCommand
if ($rc -eq '') { $rc = KV 'ReloadCommand' }
$DoReload = ($Unattended -or $PSBoundParameters.ContainsKey('ReloadCommand'))

# ------------------------------------------------------------------------------------------------------------------
# Step table helpers
# ------------------------------------------------------------------------------------------------------------------
$script:Steps = New-Object System.Collections.ArrayList
$PhaseOrder = @{ build = 0; correct = 1; bench = 2; model = 3 }

function New-Cmd {
    param([string]$Exe, [object[]]$ArgList = @(), [string]$Out = '', [string]$Err = '', [switch]$Continue, [string]$Tag = '')
    return @{ Kind = 'exe'; Exe = $Exe; Args = $ArgList; Out = $Out; Err = $Err; Continue = [bool]$Continue; Tag = $Tag }
}
function New-PsCmd {
    param([scriptblock]$Script, [hashtable]$Data = @{}, [string]$Out = '', [string]$Desc = '')
    return @{ Kind = 'ps'; Script = $Script; Data = $Data; Out = $Out; Err = ''; Continue = $false; Desc = $Desc }
}
function Add-Step([hashtable]$S) {
    if (-not $S.ContainsKey('Runs')) { $S.Runs = @($S.Run) }
    if (-not $S.ContainsKey('Run')) { $S.Run = $S.Runs[0] }
    $defaults = @{ Needs = @(); Env = @{}; ClearEnv = @(); Cmds = @(); Pass = $null; MinFreeMiB = 0; MinFreeRamGiB = 0;
        Manual = $null; Guide = ''; Gate = $null; Sidecar = $null; Note = ''; Out = '' }
    foreach ($k in $defaults.Keys) { if (-not $S.ContainsKey($k)) { $S[$k] = $defaults[$k] } }
    if (-not $S.ContainsKey('TimeoutMin')) {
        switch ($S.Phase) { 'build' { $S.TimeoutMin = 240 } 'correct' { $S.TimeoutMin = 30 } 'bench' { $S.TimeoutMin = 60 } default { $S.TimeoutMin = 120 } }
    }
    if (-not $S.ContainsKey('NeedIdle')) { $S.NeedIdle = ($S.Phase -eq 'bench' -or $S.Phase -eq 'model') }
    if ($S.Out -eq '' -and $S.Cmds.Count -gt 0) {
        foreach ($c in $S.Cmds) { if ($c.Err -ne '') { $S.Out = $c.Err } elseif ($c.Out -ne '') { $S.Out = $c.Out } }
    }
    $S.Index = $script:Steps.Count
    [void]$script:Steps.Add($S)
}
function Add-Manual([string]$Id, [string]$Run, [string]$Area, [string]$Phase, [string]$Guide, [string]$Why) {
    Add-Step @{ Id = $Id; Run = $Run; Area = $Area; Phase = $Phase; Manual = $Why; Guide = $Guide; NeedIdle = $false }
}

# ---- pass rules (the guides' own criteria) ----
function First-Match([string]$t, [string]$re) { $m = [regex]::Match($t, $re, 'Multiline'); if ($m.Success) { return $m.Value.Trim() } return '' }
function Test-Exits($x) { foreach ($e in $x) { if ($e -ne 0) { return "exit code $e" } } return '' }
function P-Default([string]$t, $x) {
    $e = Test-Exits $x; if ($e -ne '') { return "FAIL: $e" }
    $f = First-Match $t '^.*(\[FAIL\]|\bFAIL\b).*$'
    if ($f -ne '') { return "FAIL: $f" }
    return 'PASS'
}
function P-Has([string]$t, $x, [string]$re, [string]$what) {
    $e = Test-Exits $x; if ($e -ne '') { return "FAIL: $e" }
    if ($t -match $re) { return "PASS: $what" }
    return "FAIL: no '$what' line"
}
function P-Info([string]$t, $x, [string]$re = '') {
    $e = Test-Exits $x; if ($e -ne '') { return "FAIL: $e" }
    $n = ''
    if ($re -ne '') { $n = First-Match $t $re }
    if ($n -ne '') { return "INFO: $n" }
    return 'INFO: recorded; read the log'
}
function P-Cmp([string]$t, $x) {
    if ($t -match 'MISSING') { return "FAIL: $(First-Match $t '^.*MISSING.*$')" }
    if ($t -match 'DIFFERENT') { return "FAIL: $(First-Match $t '^.*DIFFERENT.*$')" }
    $e = Test-Exits $x; if ($e -ne '') { return "FAIL: $e" }
    return 'PASS: identical'
}

# ---- compare helpers used by the PowerShell check steps ----
function Compare-Bytes([string]$a, [string]$b) {
    if (-not (Test-Path $a)) { return "MISSING $a" }
    if (-not (Test-Path $b)) { return "MISSING $b" }
    $x = [IO.File]::ReadAllBytes($a); $y = [IO.File]::ReadAllBytes($b)
    $n = [Math]::Min($x.Length, $y.Length)
    for ($i = 0; $i -lt $n; $i++) { if ($x[$i] -ne $y[$i]) { return "DIFFERENT $(Split-Path $a -Leaf) vs $(Split-Path $b -Leaf): first difference at byte $i" } }
    if ($x.Length -ne $y.Length) { return "DIFFERENT $(Split-Path $a -Leaf) vs $(Split-Path $b -Leaf): lengths $($x.Length) / $($y.Length)" }
    return "SAME $(Split-Path $a -Leaf) = $(Split-Path $b -Leaf) ($($x.Length) bytes)"
}
function Get-Ids([string]$path) { return @(([IO.File]::ReadAllText($path) -split '[^0-9]+') | Where-Object { $_ -ne '' }) }
function Get-GenIds([string]$path) {
    $l = Select-String -Path $path -Pattern '^\s*GEN:' | Select-Object -Last 1
    if ($null -eq $l) { return $null }
    return @((($l.Line -replace '^\s*GEN:', '') -split '[^0-9]+') | Where-Object { $_ -ne '' })
}
function Compare-IdLists($a, $b, [string]$na, [string]$nb, [int]$firstN = 0) {
    if ($null -eq $a) { return "MISSING ids in $na" }
    if ($null -eq $b) { return "MISSING ids in $nb" }
    $n = [Math]::Min($a.Count, $b.Count)
    $first = -1
    for ($i = 0; $i -lt $n; $i++) { if ($a[$i] -ne $b[$i]) { $first = $i; break } }
    if ($first -lt 0 -and $a.Count -ne $b.Count) { $first = $n }
    if ($first -lt 0) { return "SAME $na = $nb ($($a.Count) ids)" }
    if ($firstN -gt 0 -and $first -ge $firstN) { return "SAME-FIRST-$firstN $na vs $nb (first differing position $first)" }
    return "DIFFERENT $na vs $nb (first differing position $first)"
}

# ------------------------------------------------------------------------------------------------------------------
# The step table
# ------------------------------------------------------------------------------------------------------------------
$cu = $CudaRoot -replace '\\', '/'
$vcFwd = $VcVars -replace '\\', '/'
$J = [string]$Jobs

# ============ builds (README + every guide's build section) ============
$common = @('-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release', '-DSTRATA_ENABLE_CUDA=ON', '-DSTRATA_BUILD_TESTS=ON', '-DSTRATA_NATIVE_EXPERTS=ON',
    '-DSTRATA_PORTABLE=ON', '-DSTRATA_EXPERIMENTAL_SM60=ON', '-DCMAKE_CUDA_ARCHITECTURES=70',
    "-DCMAKE_CUDA_COMPILER=$cu/bin/nvcc.exe", "-DCUDAToolkit_ROOT=$cu")
function BL([string]$id) { return (PathJoin $BuildLogDir "$id.log") }

Add-Step @{ Id = 'build.core-flash'; Runs = @('A', 'C', 'D'); Area = 'build'; Phase = 'build'; Guide = 'core.md "Building on the box"; README.md gdn_parity; batch2-core.md "Building on the box"'
    MinFreeRamGiB = 8; Out = (BL 'build.core-flash')
    Note = 'the last five targets are batch 2 (Run D, batch2-core.md)'
    Cmds = @(
        (New-Cmd 'cmake' (@('-S', 'engine', '-B', 'build-bm-flash') + $common) (BL 'build.core-flash')),
        (New-Cmd 'cmake' @('--build', 'build-bm-flash', '-j', $J, '--target', 'strata', 'qsa_prompt_attn_parity', 'qsa_select_bench', 'fused_gr_bench', 'gr_multi_parity', 'sm70_ungate_test', 'nv_defaults_test', 'gdn_parity',
                'native_i8_parity', 'b6_mmvq_bench', 'mmvq_multi_parity', 'prefill_expert_paths_bench', 'file_expert_source_test') (BL 'build.core-flash'))) }
Add-Step @{ Id = 'build.core-q4'; Runs = @('A', 'C', 'D'); Area = 'build'; Phase = 'build'; Guide = 'core.md "Building on the box"; batch2-core.md "Building on the box"'
    MinFreeRamGiB = 8; Out = (BL 'build.core-q4')
    Note = 'file_expert_source_test is batch 2 (batch2-core.md builds it in both dirs; Run D runs the build-bm-flash one)'
    Cmds = @(
        (New-Cmd 'cmake' (@('-S', 'engine', '-B', 'build-bm-q4') + $common + @('-DSTRATA_GEOMETRY=q4_lite', '-DSTRATA_WINDOW_MAX_T=128')) (BL 'build.core-q4')),
        (New-Cmd 'cmake' @('--build', 'build-bm-q4', '-j', $J, '--target', 'strata', 'q4s_parity', 'qsa_prompt_attn_parity', 'qsa_select_bench', 'sparse_check', 'qsa_index_check', 'file_expert_source_test') (BL 'build.core-q4'))) }
Add-Step @{ Id = 'build.core-q4-avx512'; Runs = @('A'); Area = 'build'; Phase = 'build'; Guide = 'core.md BM-V1a'
    MinFreeRamGiB = 8; Out = (BL 'build.core-q4-avx512')
    Note = 'targets = the executables of the tests ctest -R "q4s|rdna23" selects (the guide names no targets)'
    Cmds = @(
        (New-Cmd 'cmake' (@('-S', 'engine', '-B', 'build-bm-q4-avx512') + $common + @('-DSTRATA_GEOMETRY=q4_lite', '-DSTRATA_WINDOW_MAX_T=128', '-DSTRATA_MSVC_Q4LITE_AVX512=ON')) (BL 'build.core-q4-avx512')),
        (New-Cmd 'cmake' @('--build', 'build-bm-q4-avx512', '-j', $J, '--target', 'q4s_layout_cpu_test', 'rdna23_match_test', 'q4s_parity', 'native_i8_parity') (BL 'build.core-q4-avx512'))) }
Add-Step @{ Id = 'build.l32'; Runs = @('A', 'D'); Area = 'build'; Phase = 'build'; Guide = 'ling32-glimmer.md "Builds"; batch2-ling32.md'
    MinFreeRamGiB = 8; Out = (BL 'build.l32'); Note = 'builds every target, ling32_bm2_test (batch 2) included'
    Cmds = @(
        (New-Cmd 'cmake' @('-G', 'Ninja', '-S', 'engine/src/ling32', '-B', 'build-bm-l32', '-DCMAKE_BUILD_TYPE=Release', '-DLING32_VENDORED_ZSTD=ON', '-DLING32_CUDA=ON', '-DLING32_CUDA_ARCH=70') (BL 'build.l32')),
        (New-Cmd 'cmake' @('--build', 'build-bm-l32', '-j', $J) (BL 'build.l32'))) }
Add-Step @{ Id = 'build.gl'; Runs = @('A'); Area = 'build'; Phase = 'build'; Guide = 'ling32-glimmer.md "Builds"'
    MinFreeRamGiB = 8; Out = (BL 'build.gl')
    Cmds = @(
        (New-Cmd 'cmake' @('-G', 'Ninja', '-S', 'engine/src/glimmer', '-B', 'build-bm-gl', '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_CUDA_ARCHITECTURES=70', '-DSTRATA_BUILD_TESTS=ON') (BL 'build.gl')),
        (New-Cmd 'cmake' @('--build', 'build-bm-gl', '-j', $J) (BL 'build.gl'))) }
Add-Step @{ Id = 'build.nc'; Runs = @('A', 'C', 'D'); Area = 'build'; Phase = 'build'; Guide = 'nemochonk.md §1 (plain CMake form)'
    MinFreeRamGiB = 8; Out = (BL 'build.nc')
    Cmds = @(
        (New-Cmd 'cmake' @('-G', 'Ninja', '-S', 'engine/src/nemochonk', '-B', 'build-nc70', '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_CUDA_ARCHITECTURES=70') (BL 'build.nc')),
        (New-Cmd 'cmake' @('--build', 'build-nc70', '-j', $J, '--target', 'ncx', 'ncx_win_direct_test') (BL 'build.nc'))) }
Add-Step @{ Id = 'build.hy4'; Runs = @('A', 'B'); Area = 'build'; Phase = 'build'; Guide = 'hy4-inkling.md §2.1'
    MinFreeRamGiB = 8; Out = (BL 'build.hy4')
    Cmds = @(
        (New-Cmd 'python' @('-I', 'tools/packaging/hy4/build_cuda.py', '--variant', 'cuda12', '--platform', 'windows-x86_64', '--archs', '70', '--build-dir', 'build-hy4-70', '--out', 'out-hy4-70', '--jobs', $J) (BL 'build.hy4')),
        (New-Cmd 'cmake' @('--build', 'build-hy4-70', '-j', $J, '--target', 'strata-hy4-mla-test', 'hy4_flash_tc_legacy_test') (BL 'build.hy4'))) }
Add-Step @{ Id = 'build.hy4-legacy'; Runs = @('A'); Area = 'build'; Phase = 'build'; Guide = 'hy4-inkling.md §2.2 (BM-R32 A/B)'
    MinFreeRamGiB = 8; Out = (BL 'build.hy4-legacy')
    Cmds = @(
        (New-Cmd 'cmake' @('-G', 'Ninja', '-S', 'engine', '-B', 'build-hy4-70-legacy', '-DCMAKE_BUILD_TYPE=Release', '-DSTRATA_ENABLE_CUDA=ON', '-DSTRATA_BUILD_TESTS=OFF', '-DSTRATA_NATIVE_EXPERTS=ON', '-DSTRATA_PORTABLE=ON', '-DSTRATA_EXPERIMENTAL_SM60=ON', '-DSTRATA_BUILD_HY4=ON', '-DSTRATA_BUILD_HY4_FLASH=OFF', '-DSTRATA_BUILD_INKLING=OFF', '-DSTRATA_BUILD_INKLING2=OFF', '-DCMAKE_CUDA_ARCHITECTURES=70-real', '-DCMAKE_CUDA_FLAGS=-DHY4_SM70_GEMM_LEGACY') (BL 'build.hy4-legacy')),
        (New-Cmd 'cmake' @('--build', 'build-hy4-70-legacy', '-j', $J, '--target', 'strata-hy4') (BL 'build.hy4-legacy'))) }
$RinkA = AD 'A' 'hy4-inkling'
Add-Step @{ Id = 'build.ink'; Runs = @('A'); Area = 'build'; Phase = 'build'; Guide = 'hy4-inkling.md §2.3 (BM-P1)'
    MinFreeRamGiB = 8; Out = (BL 'build.ink')
    Pass = { param($t, $x) $r = P-Default $t $x; if ($r -ne 'PASS') { return $r }; if (@(Get-ChildItem (RepoPath 'out-ink-70') -Directory -ErrorAction SilentlyContinue).Count -eq 0) { return 'FAIL: out-ink-70 holds no package folder' }; return 'PASS' }
    Cmds = @(
        (New-Cmd 'python' @('-I', 'tools/packaging/inkling/build_windows.py', '--variant', 'cuda12', '--archs', '70', '--cuda-root', $cu, '--vcvars', $vcFwd, '--build-dir', 'build-ink-70', '--out', 'out-ink-70', '--jobs', $J) (BL 'build.ink')),
        (New-PsCmd -Desc 'copy the build log to $R\p1-inkling-build.log' -Data @{ src = (BL 'build.ink'); dst = (PathJoin $RinkA 'p1-inkling-build.log') } -Script {
                param($d) New-Item -ItemType Directory -Force (Split-Path $d.dst) | Out-Null; Copy-Item -LiteralPath $d.src -Destination $d.dst -Force; "copied to $($d.dst)" })) }
Add-Step @{ Id = 'build.ink-wordload'; Runs = @('A'); Area = 'build'; Phase = 'build'; Guide = 'hy4-inkling.md §3.3 (the R60 test is a single nvcc command)'
    MinFreeRamGiB = 4; Out = (BL 'build.ink-wordload'); Note = '-o goes to build-ink-70\ instead of the repo root (the guide writes it to the current folder)'
    Cmds = @(
        (New-PsCmd -Desc 'mkdir build-ink-70' -Data @{ d = (RepoPath 'build-ink-70') } -Script { param($d) New-Item -ItemType Directory -Force $d.d | Out-Null; "ok" }),
        (New-Cmd 'nvcc' @('-std=c++20', '-O2', '--expt-relaxed-constexpr', '-arch=sm_70', '-D_CRT_SECURE_NO_WARNINGS', '-DNOMINMAX', '-DWIN32_LEAN_AND_MEAN', '-Iengine/src/inkling2/cuda', '-Iengine/src/inkling2', '-Iengine/include', '-lcublas', 'engine/src/inkling2/cuda/ink_sk_wordload_test.cu', '-o', 'build-ink-70\ink_sk_wordload_test.exe') (BL 'build.ink-wordload'))) }
Add-Step @{ Id = 'build.dsv41-v100'; Runs = @('B'); Area = 'build'; Phase = 'build'; Guide = 'ds-official.md "Build on the box"'
    MinFreeRamGiB = 8; Out = (BL 'build.dsv41-v100')
    Cmds = @(
        (New-Cmd 'cmake' @('-G', 'Ninja', '-S', 'engine\src\dsv41', '-B', 'build\dsv41-v100', '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_CUDA_ARCHITECTURES=70', '-DSTRATA_ENABLE_CUDA=ON', '-DSTRATA_BUILD_TESTS=ON') (BL 'build.dsv41-v100')),
        (New-Cmd 'cmake' @('--build', 'build\dsv41-v100', '-j', $J, '--target', 'strata-dsv41', 'ds4_fp8_test', 'ds4_q10_cuda_test', 'ds4_q10_test', 'ds4_rules_test', 'ds4_sched_test') (BL 'build.dsv41-v100'))) }
Add-Step @{ Id = 'build.dsv41-bm'; Runs = @('A', 'B', 'C', 'D'); Area = 'build'; Phase = 'build'; Guide = 'ds-perf.md "Build (all runs)"; batch2-dsv41-ncx.md'
    MinFreeRamGiB = 8; Out = (BL 'build.dsv41-bm'); Note = 'builds every target, ds4_q10_cuda_test (batch 2 modes --q8pack, probe gate) included'
    Cmds = @(
        (New-Cmd 'cmake' @('-G', 'Ninja', '-S', 'engine/src/dsv41', '-B', 'build/dsv41-bm', '-DCMAKE_BUILD_TYPE=Release', '-DSTRATA_ENABLE_CUDA=ON', '-DSTRATA_BUILD_TESTS=ON', '-DCMAKE_CUDA_ARCHITECTURES=70') (BL 'build.dsv41-bm')),
        (New-Cmd 'cmake' @('--build', 'build/dsv41-bm', '-j', $J) (BL 'build.dsv41-bm'))) }

# ---- input files the guides generate (no model, no GPU) ----
$BmDir = PathJoin $InputsDir 'bm'
$ids4k = PathJoin $BmDir 'ids4k.txt'; $ids32k = PathJoin $BmDir 'ids32k.txt'
$idsCmds = @((New-PsCmd -Desc 'mkdir bm' -Data @{ d = $BmDir } -Script { param($d) New-Item -ItemType Directory -Force $d.d | Out-Null; 'ok' }))
foreach ($n in 4096, 16384, 32768) {
    $idsCmds += (New-Cmd 'python' @('-c', "import random;r=random.Random($n);print(','.join(str(r.randrange(1000,120000)) for _ in range($n)))") (PathJoin $BmDir "ids$($n/1024)k.txt") (PathJoin $BuildLogDir 'prep.dsperf-ids.err.log'))
}
Add-Step @{ Id = 'prep.dsperf-ids'; Runs = @('A', 'B', 'C', 'D'); Area = 'build'; Phase = 'build'; Guide = 'ds-perf.md "Model files and prompts"'; Out = $ids32k
    Pass = { param($t, $x) $e = Test-Exits $x; if ($e -ne '') { return "FAIL: $e" }; return 'PASS' }; Cmds = $idsCmds }
$NcIn = PathJoin $InputsDir 'nemochonk'; $AbPrompts = PathJoin $NcIn 'ab_prompts.json'
Add-Step @{ Id = 'prep.nc-prompts'; Runs = @('A', 'C', 'D'); Area = 'build'; Phase = 'build'; Guide = 'nemochonk.md §2 (ncx_golden_cmp.py --make-prompts)'
    Out = (PathJoin $BuildLogDir 'prep.nc-prompts.log')
    Cmds = @(
        (New-PsCmd -Desc 'mkdir' -Data @{ d = $NcIn } -Script { param($d) New-Item -ItemType Directory -Force $d.d | Out-Null; 'ok' }),
        (New-Cmd 'python' @('-I', 'engine\tests\nemochonk\ncx_golden_cmp.py', '--make-prompts', $AbPrompts) (PathJoin $BuildLogDir 'prep.nc-prompts.log'))) }
$L32In = PathJoin $InputsDir 'ling32-glimmer'; $tok4k = PathJoin $L32In 'tok4k.txt'; $tok16k = PathJoin $L32In 'tok16k.txt'
Add-Step @{ Id = 'prep.l32-tokens'; Runs = @('A', 'D'); Area = 'build'; Phase = 'build'; Guide = 'ling32-glimmer.md step 4 (deterministic token files)'
    Out = (PathJoin $BuildLogDir 'prep.l32-tokens.log')
    Cmds = @((New-PsCmd -Desc 'tok4k.txt / tok16k.txt' -Out (PathJoin $BuildLogDir 'prep.l32-tokens.log') -Data @{ d = $L32In; a = $tok4k; b = $tok16k } -Script {
                param($d) New-Item -ItemType Directory -Force $d.d | Out-Null
                (0..4095 | ForEach-Object { 1000 + (($_ * 7919) % 140000) }) -join "," | Set-Content -Encoding ascii $d.a
                (0..16383 | ForEach-Object { 1000 + (($_ * 7919) % 140000) }) -join "," | Set-Content -Encoding ascii $d.b
                "wrote $($d.a) and $($d.b)" })) }

# ============ README: from the upstream merge ============
$Rm = AD 'A' 'merge'
$passGdn = { param($t, $x) $r = P-Default $t $x; if ($r -ne 'PASS') { return $r }; $m = [regex]::Match($t, 'gdn:\s*(\d+)\s*failures'); if ($m.Success -and $m.Groups[1].Value -ne '0') { return "FAIL: $($m.Value)" }; return 'PASS' }
Add-Step @{ Id = 'A.merge.gdn-default'; Run = 'A'; Area = 'merge'; Phase = 'correct'; Needs = @('build.core-flash'); Guide = 'README.md "From the upstream merge"'
    MinFreeMiB = 768; MinFreeRamGiB = 2; Pass = $passGdn
    Cmds = @((New-Cmd (RepoPath 'build-bm-flash\gdn_parity.exe') @() (PathJoin $Rm 'gdn-default.txt'))) }
Add-Step @{ Id = 'A.merge.gdn-split'; Run = 'A'; Area = 'merge'; Phase = 'correct'; Needs = @('build.core-flash'); Guide = 'README.md "From the upstream merge"'
    MinFreeMiB = 768; MinFreeRamGiB = 2; Env = @{ STRATA_GDN_SPLIT = '1' }; Pass = $passGdn
    Cmds = @((New-Cmd (RepoPath 'build-bm-flash\gdn_parity.exe') @() (PathJoin $Rm 'gdn-split.txt'))) }

# ============ core.md ============
$RcA = AD 'A' 'core'; $RcC = AD 'C' 'core'
Add-Manual 'A.core.S5a' 'A' 'core' 'model' 'core.md BM-S5a' 'serve setup (run .bat / strata-*.json at build-bm-*\strata.exe) + needle_bench against the running server; arms base/pf/pf-nogate/pf-t16, mapped tier, q4_lite repeat'
Add-Manual 'A.core.S5b' 'A' 'core' 'model' 'core.md BM-S5b' 'serve setup, 20K-token prompt, arms base/win/win-fast; read the plan lines'
$passR1 = { param($t, $x) $r = P-Default $t $x; if ($r -ne 'PASS') { return $r }; if ($t -notmatch 'FAILURES:\s*0\b') { return 'FAIL: no "FAILURES: 0"' }; return 'PASS: FAILURES: 0 (NEWHASH vs the parent commit is A.core.R1.parent-hash)' }
Add-Step @{ Id = 'A.core.R1'; Run = 'A'; Area = 'core'; Phase = 'correct'; Needs = @('build.core-q4'); Guide = 'core.md BM-R1'
    MinFreeMiB = 1536; MinFreeRamGiB = 4; Pass = $passR1
    Cmds = @((New-Cmd (RepoPath 'build-bm-q4\qsa_prompt_attn_parity.exe') @('32768', '2048', '5') (PathJoin $RcA 'R1-parity.txt'))) }
Add-Manual 'A.core.R1.parent-hash' 'A' 'core' 'correct' 'core.md BM-R1 "Pass"' 'NEWHASH of the cases without holes must equal a build of the parent commit 0c4263d0d (needs a second build of that commit)'
$passR2d = { param($t, $x) $r = P-Default $t $x; if ($r -ne 'PASS') { return $r }; $n = First-Match $t '^INFO \[4c\].*$'; if ($n -ne '') { return "PASS: [4a]/[4b] pass; $n" }; return 'PASS' }
$passR2s = { param($t, $x) $r = P-Default $t $x; if ($r -ne 'PASS') { return $r }; if ($t -match '(?m)^INFO \[4c\]') { return 'FAIL: [4c] still INFO with STRATA_HMMA_ACT_SCALE=1 (expected a gate)' }; return 'PASS' }
Add-Step @{ Id = 'A.core.R2.default'; Run = 'A'; Area = 'core'; Phase = 'correct'; Needs = @('build.core-q4'); Guide = 'core.md BM-R2'
    MinFreeMiB = 1024; MinFreeRamGiB = 4; Pass = $passR2d
    Cmds = @((New-Cmd (RepoPath 'build-bm-q4\q4s_parity.exe') @() (PathJoin $RcA 'R2-default.txt'))) }
Add-Step @{ Id = 'A.core.R2.scale'; Run = 'A'; Area = 'core'; Phase = 'correct'; Needs = @('build.core-q4'); Guide = 'core.md BM-R2'
    MinFreeMiB = 1024; MinFreeRamGiB = 4; Env = @{ STRATA_HMMA_ACT_SCALE = '1' }; Pass = $passR2s
    Cmds = @((New-Cmd (RepoPath 'build-bm-q4\q4s_parity.exe') @() (PathJoin $RcA 'R2-scale.txt'))) }
Add-Step @{ Id = 'A.core.R2.cmp'; Run = 'A'; Area = 'core'; Phase = 'correct'; Needs = @('step:A.core.R2.default', 'step:A.core.R2.scale'); Guide = 'core.md BM-R2 "Pass" ([4b] max_rel_l2 equal in both files)'
    Pass = { param($t, $x) P-Cmp $t $x }
    Cmds = @((New-PsCmd -Desc 'compare the [4b] max_rel_l2 values' -Out (PathJoin $RcA 'R2-4b-compare.txt') -Data @{ a = (PathJoin $RcA 'R2-default.txt'); b = (PathJoin $RcA 'R2-scale.txt') } -Script {
                param($d)
                $re = 'PASS \[4b[^\]]*\].*?max_rel_l2=(\S+)'   # q4s_parity prints "PASS [4b/4] ..."
                $va = @(Select-String -Path $d.a -Pattern $re | ForEach-Object { $_.Matches[0].Groups[1].Value })
                $vb = @(Select-String -Path $d.b -Pattern $re | ForEach-Object { $_.Matches[0].Groups[1].Value })
                if ($va.Count -eq 0) { return "MISSING [4b] lines in R2-default.txt" }
                if (($va -join ',') -eq ($vb -join ',')) { "SAME [4b] max_rel_l2: $($va -join ', ')" } else { "DIFFERENT [4b] max_rel_l2: default $($va -join ', ') / scale $($vb -join ', ')" } })) }
$passR4 = { param($t, $x) P-Has $t $x 'fused_gr_bench:\s*0 differing' 'fused_gr_bench: 0 differing' }
Add-Step @{ Id = 'A.core.R4.base'; Run = 'A'; Area = 'core'; Phase = 'bench'; Needs = @('build.core-flash'); Guide = 'core.md BM-R4'
    MinFreeMiB = 1024; MinFreeRamGiB = 2; Pass = $passR4
    Cmds = @((New-Cmd (RepoPath 'build-bm-flash\fused_gr_bench.exe') @('500', '1', '8') (PathJoin $RcA 'R4-base.txt'))) }
Add-Step @{ Id = 'A.core.R4.pf'; Run = 'A'; Area = 'core'; Phase = 'bench'; Needs = @('build.core-flash'); Guide = 'core.md BM-R4'
    MinFreeMiB = 1024; MinFreeRamGiB = 2; Env = @{ STRATA_GR_V2_PREFETCH = '1' }; Pass = $passR4
    Cmds = @((New-Cmd (RepoPath 'build-bm-flash\fused_gr_bench.exe') @('500', '1', '8') (PathJoin $RcA 'R4-pf.txt'))) }
Add-Step @{ Id = 'A.core.R4.hash'; Run = 'A'; Area = 'core'; Phase = 'bench'; NeedIdle = $false; Needs = @('step:A.core.R4.base', 'step:A.core.R4.pf'); Guide = 'core.md BM-R4 "Pass" (every hash equal)'
    Pass = { param($t, $x) P-Cmp $t $x }
    Cmds = @((New-PsCmd -Desc 'compare every hash in R4-pf with R4-base' -Out (PathJoin $RcA 'R4-hash-compare.txt') -Data @{ a = (PathJoin $RcA 'R4-base.txt'); b = (PathJoin $RcA 'R4-pf.txt') } -Script {
                param($d)
                $ha = @(Select-String -Path $d.a -Pattern 'hash ([0-9a-f]{16})' | ForEach-Object { $_.Matches[0].Groups[1].Value })
                $hb = @(Select-String -Path $d.b -Pattern 'hash ([0-9a-f]{16})' | ForEach-Object { $_.Matches[0].Groups[1].Value })
                if ($ha.Count -eq 0) { return 'MISSING hash lines in R4-base.txt' }
                if (($ha -join ',') -eq ($hb -join ',')) { "SAME $($ha.Count) hashes" } else { "DIFFERENT hashes: base $($ha.Count), pf $($hb.Count); first base/pf: $($ha[0]) / $($hb[0])" } })) }
$passGrm = { param($t, $x) P-Has $t $x 'gr_multi:\s*\d+ cases,\s*0 failures' 'gr_multi: ... 0 failures' }
Add-Step @{ Id = 'A.core.R4.grmulti'; Run = 'A'; Area = 'core'; Phase = 'correct'; Needs = @('build.core-flash'); Guide = 'core.md BM-R4'
    MinFreeMiB = 768; MinFreeRamGiB = 2; Pass = $passGrm
    Cmds = @((New-Cmd (RepoPath 'build-bm-flash\gr_multi_parity.exe') @() (PathJoin $RcA 'R4-gr-multi-parity-base.txt'))) }
Add-Step @{ Id = 'A.core.R4.grmulti-pf'; Run = 'A'; Area = 'core'; Phase = 'correct'; Needs = @('build.core-flash'); Guide = 'core.md BM-R4'
    MinFreeMiB = 768; MinFreeRamGiB = 2; Env = @{ STRATA_GR_V2_PREFETCH = '1' }; Pass = $passGrm
    Cmds = @((New-Cmd (RepoPath 'build-bm-flash\gr_multi_parity.exe') @() (PathJoin $RcA 'R4-gr-multi-parity-pf.txt'))) }
Add-Step @{ Id = 'A.core.V1a'; Run = 'A'; Area = 'core'; Phase = 'correct'; Needs = @('build.core-q4-avx512'); Guide = 'core.md BM-V1a'
    MinFreeMiB = 1024; MinFreeRamGiB = 4; TimeoutMin = 45
    Pass = { param($t, $x) $e = Test-Exits $x; if ($e -ne '') { return "FAIL: ctest $e" }; return 'PASS: ctest all passed' }
    Cmds = @((New-Cmd 'ctest' @('--test-dir', 'build-bm-q4-avx512', '-R', 'q4s|rdna23', '--output-on-failure') (PathJoin $RcA 'V1a-ctest.txt'))) }
Add-Manual 'A.core.V2a' 'A' 'core' 'model' 'core.md BM-V2a' 'serve setup + needle_bench (--lengths 32k,64k), 64K prompt, greedy diffs to read; arms base/wmma/inplace/both'
Add-Step @{ Id = 'C.core.V7a.ungate'; Run = 'C'; Area = 'core'; Phase = 'correct'; Needs = @('build.core-flash'); Guide = 'core.md BM-V7a'
    MinFreeMiB = 0; MinFreeRamGiB = 1
    Cmds = @((New-Cmd (RepoPath 'build-bm-flash\sm70_ungate_test.exe') @() (PathJoin $RcC 'V7a-ungate-test.txt'))) }
$passVerdict = { param($t, $x) $last = (($t -split "`r?`n") | Where-Object { $_.Trim() -ne '' } | Select-Object -Last 1); if ($null -ne $last -and $last -match '^\s*VERDICT: SAME') { return "PASS: $($last.Trim())" }; return "FAIL: last line '$last'" }
Add-Step @{ Id = 'C.core.V7a.sparse'; Run = 'C'; Area = 'core'; Phase = 'correct'; Needs = @('build.core-q4'); Guide = 'core.md BM-V7a'
    MinFreeMiB = 1024; MinFreeRamGiB = 2; Env = @{ STRATA_SM70_UNGATE = '1' }; Pass = $passVerdict
    Cmds = @((New-Cmd (RepoPath 'build-bm-q4\sparse_check.exe') @() (PathJoin $RcC 'V7a-sparse.txt'))) }
Add-Step @{ Id = 'C.core.V7a.index'; Run = 'C'; Area = 'core'; Phase = 'correct'; Needs = @('build.core-q4'); Guide = 'core.md BM-V7a'
    MinFreeMiB = 1024; MinFreeRamGiB = 2; Env = @{ STRATA_SM70_UNGATE = '1' }; Pass = $passVerdict
    Cmds = @((New-Cmd (RepoPath 'build-bm-q4\qsa_index_check.exe') @() (PathJoin $RcC 'V7a-index.txt'))) }
Add-Manual 'C.core.V7a.e2e' 'C' 'core' 'model' 'core.md BM-V7a "Tests" (end-to-end, KQP)' 'serve setup: q4_lite UD-Q4_K_M decode + greedy with STRATA_ROUTER_FUSE/QSA_INDEX_FUSE with and without STRATA_SM70_UNGATE; KQP prompt speed'
$passSelBase = { param($t, $x) $e = Test-Exits $x; if ($e -ne '') { return "FAIL: $e" }; if ($t -match 'fast scorer not available') { return "INFO: $(First-Match $t '^.*fast scorer not available.*$')" }; return 'INFO: base run recorded (no "fast scorer not available" line)' }
$passSelF16 = { param($t, $x) $e = Test-Exits $x; if ($e -ne '') { return "FAIL: $e" }; $l = First-Match $t '^.*accuracy vs FP64.*$'; if ($l -match '^PASS') { return "PASS: $l" }; if ($l -ne '') { return "FAIL: $l" }; return 'FAIL: no accuracy line' }
foreach ($sel in @(@{ n = '131072'; s = '' }, @{ n = '32768'; s = '-32k' })) {
    Add-Step @{ Id = "C.core.V7b.sel-base$($sel.s)"; Run = 'C'; Area = 'core'; Phase = 'bench'; Needs = @('build.core-flash'); Guide = 'core.md BM-V7b (scorer)'
        MinFreeMiB = 2048; MinFreeRamGiB = 4; Pass = $passSelBase
        Cmds = @((New-Cmd (RepoPath 'build-bm-flash\qsa_select_bench.exe') @($sel.n, '256', '3', '262144') (PathJoin $RcC "V7b-sel-base$($sel.s).txt"))) }
    Add-Step @{ Id = "C.core.V7b.sel-f16x3$($sel.s)"; Run = 'C'; Area = 'core'; Phase = 'bench'; Needs = @('build.core-flash'); Guide = 'core.md BM-V7b (scorer)'
        MinFreeMiB = 2048; MinFreeRamGiB = 4; Env = @{ STRATA_SELECT_F16 = '3' }; Pass = $passSelF16
        Cmds = @((New-Cmd (RepoPath 'build-bm-flash\qsa_select_bench.exe') @($sel.n, '256', '3', '262144') (PathJoin $RcC "V7b-sel-f16x3$($sel.s).txt"))) }
}
$passQ4 = { param($t, $x) $e = Test-Exits $x; if ($e -ne '') { return "FAIL: $e" }; $q = @(($t -split "`r?`n") | Where-Object { $_ -match 'q4_0' -and ($_ -match '\bPASS\b' -or $_ -match '\bFAIL\b' -or $_ -match 'SKIP') }); if ($q.Count -eq 0) { return 'FAIL: no q4_0 result lines' }; $bad = @($q | Where-Object { $_ -notmatch '\bPASS\b' }); if ($bad.Count -gt 0) { return "FAIL: $($bad[0].Trim())" }; return "PASS: $($q.Count) q4_0 lines PASS" }
Add-Step @{ Id = 'C.core.V7b.q4'; Run = 'C'; Area = 'core'; Phase = 'correct'; Needs = @('build.core-q4'); Guide = 'core.md BM-V7b (Q4_0-KV)'
    MinFreeMiB = 1536; MinFreeRamGiB = 4; Env = @{ STRATA_PROMPT_ATTN_Q4_V70 = '1' }; Pass = $passQ4
    Cmds = @((New-Cmd (RepoPath 'build-bm-q4\qsa_prompt_attn_parity.exe') @('32768', '2048', '5') (PathJoin $RcC 'V7b-q4-parity.txt'))) }
Add-Step @{ Id = 'C.core.V7b.q4-1500'; Run = 'C'; Area = 'core'; Phase = 'correct'; Needs = @('build.core-q4'); Guide = 'core.md BM-V7b (Q4_0-KV, "also 1500 1500 5")'
    MinFreeMiB = 1024; MinFreeRamGiB = 2; Env = @{ STRATA_PROMPT_ATTN_Q4_V70 = '1' }; Pass = $passQ4
    Cmds = @((New-Cmd (RepoPath 'build-bm-q4\qsa_prompt_attn_parity.exe') @('1500', '1500', '5') (PathJoin $RcC 'V7b-q4-parity-1500.txt'))) }
Add-Manual 'C.core.V7b.e2e' 'C' 'core' 'model' 'core.md BM-V7b (both items, end-to-end)' 'serve setup: 64K needles + greedy for the scorer; q4_lite --kv q4_0 32K prompt tok/s with/without STRATA_PROMPT_ATTN_Q4_V70, needles 3/3'
Add-Manual 'C.core.R6' 'C' 'core' 'model' 'core.md BM-R6' 'needs a build of the parent commit 0d6237546: [4b] rel_l2 unchanged (see A.core.R2.default) and q4_lite 8K prompt tok/s vs the parent'

# ============ ds-official.md (Run B) ============
$Rdo = AD 'B' 'ds-official'
$EXEo = RepoPath 'build\dsv41-v100\strata-dsv41.exe'
$GG = KS 'DsOfficialGG'; $EG = KS 'DsOfficialEG'; $OFF = KS 'DsOfficialOFF'; $Mo = KS 'DsOfficialM'
$meta = "$OFF\DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf"
Add-Step @{ Id = 'B.dsofficial.pytest-repack'; Run = 'B'; Area = 'ds-official'; Phase = 'correct'; Guide = 'ds-official.md "Build on the box" (Python tests)'
    MinFreeRamGiB = 2; Pass = { param($t, $x) $e = Test-Exits $x; if ($e -ne '') { return "FAIL: pytest $e" }; return "PASS: $(First-Match $t '^.*passed.*$')" }
    Cmds = @((New-Cmd 'python' @('-I', '-m', 'pytest', '-q', 'tools\ds4\test_official_to_gguf.py') (PathJoin $Rdo 'pytest-official-to-gguf.txt'))) }
Add-Step @{ Id = 'B.dsofficial.pytest-terminal'; Run = 'B'; Area = 'ds-official'; Phase = 'correct'; Guide = 'ds-official.md "Build on the box" (Python tests)'
    MinFreeRamGiB = 2; Pass = { param($t, $x) $e = Test-Exits $x; if ($e -ne '') { return "FAIL: pytest $e" }; return "PASS: $(First-Match $t '^.*passed.*$')" }
    Cmds = @((New-Cmd 'python' @('-I', '-m', 'pytest', '-q', 'terminal\tests\terminal\test_dsv41_official.py', 'terminal\tests\terminal\test_dsv41_family.py') (PathJoin $Rdo 'pytest-terminal.txt'))) }
Add-Step @{ Id = 'B.dsofficial.fp8-test'; Run = 'B'; Area = 'ds-official'; Phase = 'correct'; Needs = @('build.dsv41-v100'); Guide = 'ds-official.md §3'
    MinFreeMiB = 1024; MinFreeRamGiB = 2; Pass = { param($t, $x) P-Has $t $x 'ALL ds4_fp8_test CHECKS PASSED' 'ALL ds4_fp8_test CHECKS PASSED' }
    Cmds = @((New-Cmd (RepoPath 'build\dsv41-v100\ds4_fp8_test.exe') @() (PathJoin $Rdo 'fp8_test.log'))) }
Add-Step @{ Id = 'B.dsofficial.fp8-bench'; Run = 'B'; Area = 'ds-official'; Phase = 'bench'; Needs = @('build.dsv41-v100'); Guide = 'ds-official.md §3 (bench, report the table)'
    MinFreeMiB = 2048; MinFreeRamGiB = 2; Pass = { param($t, $x) P-Info $t $x }
    Cmds = @((New-Cmd (RepoPath 'build\dsv41-v100\ds4_fp8_test.exe') @('--bench') (PathJoin $Rdo 'fp8_bench.log'))) }
Add-Step @{ Id = 'B.dsofficial.plan'; Run = 'B'; Area = 'ds-official'; Phase = 'model'; NeedIdle = $false; Guide = 'ds-official.md §1(a) (the plan: save as plan.txt)'
    MinFreeRamGiB = 1; TimeoutMin = 10; Pass = { param($t, $x) P-Info $t $x }
    Cmds = @((New-Cmd 'strata' @('launch', '--family', 'deepseek41', '--model', 'Official-FP8', '--plan') (PathJoin $Rdo 'plan.txt'))) }
$dlGate = {
    param($s)
    $off = KV 'DsOfficialOFF'; if ($null -eq $off) { return 'SKIP: set DsOfficialM in the models file' }
    $have = $true
    for ($i = 1; $i -le 48; $i++) { if (-not (Test-Path (PathJoin $off ('model-{0:D5}-of-00048.safetensors' -f $i)))) { $have = $false; break } }
    foreach ($f in 'config.json', 'model.safetensors.index.json', 'DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf') { if (-not (Test-Path (PathJoin $off $f))) { $have = $false } }
    if ($have) { return 'INFO: the official shards are already in DsOfficialOFF; no download' }
    if (-not $script:AllowDownload) { return 'SKIP: the official download is 475 GiB: pass -AllowDownload (or download by hand, ds-official.md §1)' }
    try {
        $root = [IO.Path]::GetPathRoot((KV 'DsOfficialM'))
        $free = (New-Object IO.DriveInfo $root).AvailableFreeSpace / 1GB
        if ($free -lt 760) { return ("SKIP: {0:N0} GB free on {1}; the guide asks for about 800 GB (shards + repack)" -f $free, $root) }
    } catch { }
    return $null
}
Add-Step @{ Id = 'B.dsofficial.download'; Run = 'B'; Area = 'ds-official'; Phase = 'model'; NeedIdle = $false; Needs = @('key:DsOfficialM'); Guide = 'ds-official.md §1(b) (by hand)'
    MinFreeRamGiB = 2; TimeoutMin = 1440; Gate = $dlGate; Out = (PathJoin $Rdo 'download.txt')
    Pass = { param($t, $x) $e = Test-Exits $x; if ($e -ne '') { return "FAIL: $e (see download.log)" }; return "PASS: $(First-Match $t '^wall.*$')" }
    Cmds = @(
        (New-Cmd 'pip' @('install', '-U', 'huggingface_hub[cli]') (PathJoin $Rdo 'download.log')),
        (New-Cmd 'hf' @('download', 'deepseek-ai/DeepSeek-V4.1-Flash-1214', '--local-dir', $OFF, '--include', 'model-*.safetensors', 'config.json', 'model.safetensors.index.json') (PathJoin $Rdo 'download.log')),
        (New-Cmd 'hf' @('download', 'ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF', 'DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf', '--local-dir', $OFF) (PathJoin $Rdo 'download.log')),
        (New-Cmd 'hf' @('download', 'ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF', 'dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf', 'mmproj-DeepSeek-V4.1-Flash-1214-Q8_0.gguf', '--local-dir', $Mo) (PathJoin $Rdo 'download.log')),
        (New-PsCmd -Desc 'record wall time and MB/s in download.txt' -Out (PathJoin $Rdo 'download.txt') -Data @{ off = $OFF } -Script {
                param($d)
                $secs = ((Get-Date) - $script:CurStepStart).TotalSeconds
                $bytes = (Get-ChildItem $d.off -Filter 'model-*.safetensors' -File -ErrorAction SilentlyContinue | Measure-Object Length -Sum).Sum
                if ($null -eq $bytes) { $bytes = 0 }
                "wall {0:N0} s ({1:N2} h), {2:N0} bytes in model-*.safetensors, average {3:N1} MB/s" -f $secs, ($secs / 3600), $bytes, ($bytes / 1e6 / [Math]::Max($secs, 1)) })) }
$repackGate = { param($s) $gg = KV 'DsOfficialGG'; if ($null -eq $gg) { return $null }; if ((Test-Path $gg) -and -not (Test-Path "$gg.part")) { return 'INFO: the repacked GGUF already exists (guide: skip the first command if the launcher repacked)' }; return $null }
$passRepack = { param($t, $x) $e = Test-Exits $x; if ($e -ne '') { return "FAIL: $e" }
    if ($t -match 'NaN code|NaN scale') { return "FAIL: $(First-Match $t '^.*NaN (code|scale).*$')" }
    if ($t -notmatch 'wrote 278\.3\d GiB \(1044 tensors\)') { return 'FAIL: no "wrote 278.3x GiB (1044 tensors)" line' }
    if ($t -notmatch 'verify: OK.*bit-identical') { return 'FAIL: no "verify: OK - ... bit-identical" line' }
    $gg = KV 'DsOfficialGG'; if (Test-Path "$gg.part") { return 'FAIL: a .part file is left beside the GGUF' }
    return 'PASS: wrote 278.3x GiB (1044 tensors), verify OK' }
Add-Step @{ Id = 'B.dsofficial.repack'; Run = 'B'; Area = 'ds-official'; Phase = 'model'; NeedIdle = $false; Needs = @('key:DsOfficialM', 'step:B.dsofficial.download'); Guide = 'ds-official.md §2'
    MinFreeRamGiB = 8; TimeoutMin = 240; Gate = $repackGate; Pass = $passRepack; Out = (PathJoin $Rdo 'repack.log')
    Cmds = @(
        (New-Cmd 'python' @('-I', 'tools\ds4\official_to_gguf.py', '--src', $OFF, '--meta', $meta, '--out', $GG, '--verify') (PathJoin $Rdo 'repack.log')),
        (New-PsCmd -Desc 'append the Measure-Command time to repack.log' -Data @{ log = (PathJoin $Rdo 'repack.log') } -Script {
                param($d) $secs = ((Get-Date) - $script:CurStepStart).TotalSeconds
                Add-Content -Path $d.log -Value ("`r`nTotalSeconds      : {0:N1}`r`nTotalMinutes      : {1:N2}" -f $secs, ($secs / 60)); 'appended' })) }
Add-Step @{ Id = 'B.dsofficial.verify512'; Run = 'B'; Area = 'ds-official'; Phase = 'model'; NeedIdle = $false; Needs = @('file:DsOfficialGG'); Guide = 'ds-official.md §2'
    MinFreeRamGiB = 8; TimeoutMin = 120
    Pass = { param($t, $x) $e = Test-Exits $x; if ($e -ne '') { return "FAIL: $e" }; if ($t -match 'NaN code|NaN scale') { return 'FAIL: NaN code/scale' }; if ($t -match 'verify: OK.*bit-identical') { return 'PASS: verify OK, bit-identical' }; return 'FAIL: no "verify: OK - ... bit-identical" line' }
    Cmds = @((New-Cmd 'python' @('-I', 'tools\ds4\official_to_gguf.py', '--src', $OFF, '--meta', $meta, '--out', $GG, '--verify-only', '--verify-samples', '512') (PathJoin $Rdo 'verify512.log'))) }
function SsdSidecar([string]$name) {
    return "Get-Counter '\PhysicalDisk(_Total)\Disk Read Bytes/sec','\PhysicalDisk(_Total)\Disk Reads/sec' -SampleInterval 1 -MaxSamples 300 | Export-Counter -Force -Path '$(PathJoin $Rdo "ssd-$name.csv")' -FileFormat CSV"
}
$dsRunArgs = @('--model', $GG, '--engram', $EG, '--dspark', 'off', '--vision', 'off', '--max-context', '131072', '--eos', '1', '--verbose')
$passDsRun = { param($t, $x) $e = Test-Exits $x; if ($e -ne '') { return "FAIL: $e" }; if ($t -match '(?im)^.*ds4 gguf.*(error|fail).*$') { return "FAIL: $(First-Match $t '(?i)^.*ds4 gguf.*$')" }; $d = First-Match $t '^.*decode:.*$'; if ($d -ne '') { return "INFO: $d" }; return 'INFO: finished; read the placement / prompt / decode lines' }
$dsNeeds = @('build.dsv41-v100', 'file:DsOfficialGG', 'key:DsOfficialEG')
Add-Step @{ Id = 'B.dsofficial.greedy'; Run = 'B'; Area = 'ds-official'; Phase = 'model'; Needs = $dsNeeds; Guide = 'ds-official.md §4(a)'
    MinFreeMiB = 30000; MinFreeRamGiB = 160; TimeoutMin = 90; Sidecar = (SsdSidecar 'greedy'); Pass = $passDsRun; Out = (PathJoin $Rdo 'greedy.log')
    Cmds = @(
        (New-Cmd 'python' @('-I', 'tools\ds4\ds41_tokens.py', 'encode', '--gguf', $GG, '--bos', '--text', 'The capital of France is') (PathJoin $Rdo 'greedy.prompt-ids.txt') (PathJoin $Rdo 'greedy.encode.log')),
        (New-Cmd $EXEo ($dsRunArgs + @('--ids', "<<file:$(PathJoin $Rdo 'greedy.prompt-ids.txt')>>", '--n', '48')) (PathJoin $Rdo 'greedy.ids') (PathJoin $Rdo 'greedy.log')),
        (New-Cmd 'python' @('-I', 'tools\ds4\ds41_tokens.py', 'decode', '--gguf', $GG, '--ids-file', (PathJoin $Rdo 'greedy.ids')) (PathJoin $Rdo 'greedy.txt') (PathJoin $Rdo 'greedy.decode.log'))) }
$p4kSrc = @('code', 'docs', 'english', 'multilingual', 'agent') | ForEach-Object { RepoPath "terminal\data\quant_quality\v1\$_.txt" }
$p4kIds = PathJoin $Rdo 'p4k.prompt-ids.txt'
Add-Step @{ Id = 'B.dsofficial.p4k-prep'; Run = 'B'; Area = 'ds-official'; Phase = 'model'; NeedIdle = $false; Needs = @('file:DsOfficialGG'); Guide = 'ds-official.md §4(b) (prompt file + ids)'
    MinFreeRamGiB = 4; TimeoutMin = 20; Out = (PathJoin $Rdo 'p4k.encode.log')
    Pass = { param($t, $x) $e = Test-Exits $x; if ($e -ne '') { return "FAIL: $e" }; return 'PASS' }
    Cmds = @(
        (New-PsCmd -Desc 'Get-Content the five quant-quality texts | Set-Content -Encoding utf8 $R\p4k.txt' -Data @{ src = $p4kSrc; dst = (PathJoin $Rdo 'p4k.txt') } -Script { param($d) Get-Content $d.src | Set-Content -Encoding utf8 $d.dst; "wrote $($d.dst)" }),
        (New-Cmd 'python' @('-I', 'tools\ds4\ds41_tokens.py', 'encode', '--gguf', $GG, '--bos', '--file', (PathJoin $Rdo 'p4k.txt'), '--max', '4096') $p4kIds (PathJoin $Rdo 'p4k.encode.log'))) }
$p4kArgs = @('--ids', "<<file:$p4kIds>>", '--n', '256')
Add-Step @{ Id = 'B.dsofficial.p4k'; Run = 'B'; Area = 'ds-official'; Phase = 'model'; Needs = ($dsNeeds + @('step:B.dsofficial.p4k-prep')); Guide = 'ds-official.md §4(b)'
    MinFreeMiB = 30000; MinFreeRamGiB = 160; TimeoutMin = 120; Sidecar = (SsdSidecar 'p4k'); Pass = $passDsRun
    Cmds = @((New-Cmd $EXEo ($dsRunArgs + $p4kArgs) (PathJoin $Rdo 'p4k.ids') (PathJoin $Rdo 'p4k.log'))) }
Add-Step @{ Id = 'B.dsofficial.p4k-exact'; Run = 'B'; Area = 'ds-official'; Phase = 'model'; Needs = ($dsNeeds + @('step:B.dsofficial.p4k-prep')); Guide = 'ds-official.md §4(b)'
    MinFreeMiB = 30000; MinFreeRamGiB = 160; TimeoutMin = 120; Env = @{ DS4_FP8_PREFILL = 'exact' }; Sidecar = (SsdSidecar 'p4k-exact'); Pass = $passDsRun
    Cmds = @((New-Cmd $EXEo ($dsRunArgs + $p4kArgs) (PathJoin $Rdo 'p4k-exact.ids') (PathJoin $Rdo 'p4k-exact.log'))) }
Add-Step @{ Id = 'B.dsofficial.p4k-dspark'; Run = 'B'; Area = 'ds-official'; Phase = 'model'; Needs = ($dsNeeds + @('step:B.dsofficial.p4k-prep')); Guide = 'ds-official.md §4(b)'
    MinFreeMiB = 30000; MinFreeRamGiB = 160; TimeoutMin = 120; Sidecar = (SsdSidecar 'p4k-dspark'); Pass = $passDsRun
    Cmds = @((New-Cmd $EXEo @('--model', $GG, '--engram', $EG, '--dspark-gguf', "$Mo\dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf", '--dspark', 'auto', '--vision', 'off', '--max-context', '131072', '--eos', '1', '--verbose', '--ids', "<<file:$p4kIds>>", '--n', '256') (PathJoin $Rdo 'p4k-dspark.ids') (PathJoin $Rdo 'p4k-dspark.log'))) }
Add-Step @{ Id = 'B.dsofficial.p4k-cmp'; Run = 'B'; Area = 'ds-official'; Phase = 'model'; NeedIdle = $false; Needs = @('step:B.dsofficial.p4k', 'step:B.dsofficial.p4k-exact'); Guide = 'ds-official.md §4 "Pass" (first 32 tokens) and "Default flip"'
    Pass = { param($t, $x) if ($t -match 'DIFFERENT|MISSING') { return "FAIL: $(First-Match $t '^.*(DIFFERENT|MISSING).*$')" }; return "PASS: $(First-Match $t '^(SAME).*$')" }
    Cmds = @((New-PsCmd -Desc 'p4k.ids vs p4k-exact.ids (first 32 tokens) + prompt lines' -Out (PathJoin $Rdo 'p4k-compare.txt') -Data @{ a = (PathJoin $Rdo 'p4k.ids'); b = (PathJoin $Rdo 'p4k-exact.ids'); la = (PathJoin $Rdo 'p4k.log'); lb = (PathJoin $Rdo 'p4k-exact.log') } -Script {
                param($d)
                Compare-IdLists (Get-Ids $d.a) (Get-Ids $d.b) 'p4k.ids' 'p4k-exact.ids' 32
                "p4k.log       $((Select-String -Path $d.la -Pattern '^.*prompt:.*$' | Select-Object -First 1).Line)"
                "p4k-exact.log $((Select-String -Path $d.lb -Pattern '^.*prompt:.*$' | Select-Object -First 1).Line)"
                'default flip: DS4_FP8_PREFILL=exact only if the exact prompt time is <= 1.02x the auto one' })) }
$sanity = @('The capital of France is', 'def fibonacci(n):', "Q: What is 17 * 23?`nA:", 'The three primary colors are')
for ($i = 0; $i -lt 4; $i++) {
    $n = $i + 1
    Add-Step @{ Id = "B.dsofficial.sanity-$n"; Run = 'B'; Area = 'ds-official'; Phase = 'model'; Needs = $dsNeeds; Guide = 'ds-official.md §5(a) (judge the text)'
        MinFreeMiB = 30000; MinFreeRamGiB = 160; TimeoutMin = 90; Out = (PathJoin $Rdo "sanity-$n.txt")
        Pass = { param($t, $x) $e = Test-Exits $x; if ($e -ne '') { return "FAIL: $e" }; return 'INFO: read the text: fluent, on-topic, Paris / working Fibonacci / 391' }
        Cmds = @(
            (New-Cmd 'python' @('-I', 'tools\ds4\ds41_tokens.py', 'encode', '--gguf', $GG, '--bos', '--text', $sanity[$i]) (PathJoin $Rdo "sanity-$n.prompt-ids.txt") (PathJoin $Rdo "sanity-$n.encode.log")),
            (New-Cmd $EXEo ($dsRunArgs + @('--ids', "<<file:$(PathJoin $Rdo "sanity-$n.prompt-ids.txt")>>", '--n', '64')) (PathJoin $Rdo "sanity-$n.ids") (PathJoin $Rdo "sanity-$n.log")),
            (New-Cmd 'python' @('-I', 'tools\ds4\ds41_tokens.py', 'decode', '--gguf', $GG, '--ids-file', (PathJoin $Rdo "sanity-$n.ids")) (PathJoin $Rdo "sanity-$n.txt") (PathJoin $Rdo "sanity-$n.decode.log"))) }
}
Add-Step @{ Id = 'B.dsofficial.score-prep'; Run = 'B'; Area = 'ds-official'; Phase = 'model'; NeedIdle = $false; Needs = @('file:DsOfficialGG'); Guide = 'ds-official.md §5(b)'
    MinFreeRamGiB = 8; TimeoutMin = 30; Out = (PathJoin $Rdo 'score-prep.log')
    Pass = { param($t, $x) $e = Test-Exits $x; if ($e -ne '') { return "FAIL: $e" }; return 'PASS' }
    Cmds = @(
        (New-Cmd 'python' @('terminal\tools\strata_tokenizer.py', '--gguf', $GG, '--out', (PathJoin $Rdo 'tok')) (PathJoin $Rdo 'score-prep.log')),
        (New-Cmd 'python' @('terminal\tools\quant_quality.py', 'ids', '--tokenizer', (PathJoin $Rdo 'tok\tokenizer'), '--out', (PathJoin $Rdo 'ds41.ids.json')) (PathJoin $Rdo 'score-prep.log'))) }
$scoreArgs = @('--dspark', 'off', '--vision', 'off', '--eos', '1', '--score', (PathJoin $Rdo 'ds41.ids.json'))
Add-Step @{ Id = 'B.dsofficial.score-official'; Run = 'B'; Area = 'ds-official'; Phase = 'model'; Needs = ($dsNeeds + @('step:B.dsofficial.score-prep')); Guide = 'ds-official.md §5(b)'
    MinFreeMiB = 30000; MinFreeRamGiB = 160; TimeoutMin = 240; Pass = { param($t, $x) P-Info $t $x }
    Cmds = @((New-Cmd $EXEo (@('--model', $GG, '--engram', $EG) + $scoreArgs + @('--score-out', (PathJoin $Rdo 'official.tsv'))) (PathJoin $Rdo 'score-official.stdout.txt') (PathJoin $Rdo 'score-official.log'))) }
$iq2o = "$Mo\DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00005.gguf"
Add-Step @{ Id = 'B.dsofficial.score-iq2xxs'; Run = 'B'; Area = 'ds-official'; Phase = 'model'; Needs = @('build.dsv41-v100', 'key:DsOfficialEG', 'step:B.dsofficial.score-prep'); Guide = 'ds-official.md §5(b) (needs the 5 IQ2_XXS shards in $M)'
    MinFreeMiB = 28000; MinFreeRamGiB = 120; TimeoutMin = 240; Pass = { param($t, $x) P-Info $t $x }
    Gate = { param($s) $f = "$(KV 'DsOfficialM')\DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00005.gguf"; if (-not (Test-Path $f)) { return "SKIP: $f not found (the IQ2_XXS run needs its 5 shards in DsOfficialM)" }; return $null }
    Cmds = @((New-Cmd $EXEo (@('--model', $iq2o, '--engram', $EG) + $scoreArgs + @('--score-out', (PathJoin $Rdo 'iq2xxs.tsv'))) (PathJoin $Rdo 'score-iq2xxs.stdout.txt') (PathJoin $Rdo 'score-iq2xxs.log'))) }
function P-Kl([string]$t, $x, [double]$minTop1, [double]$maxKl) {
    $e = Test-Exits $x; if ($e -ne '') { return "FAIL: $e" }
    $ms = [regex]::Matches($t, 'top-1\s+([\d.]+)%\s+KL mean\s+([\d.eE+-]+)')
    if ($ms.Count -eq 0) { return 'INFO: no "top-1 ... KL mean" rows parsed; read the file' }
    foreach ($m in $ms) {
        $a = [double]$m.Groups[1].Value; $k = [double]$m.Groups[2].Value
        if ($a -lt $minTop1 -or $k -ge $maxKl) { return "FAIL: top-1 $a% / KL mean $k (need >= $minTop1% and < $maxKl)" }
    }
    return "PASS: $($ms.Count) rows, top-1 >= $minTop1% and KL mean < $maxKl"
}
Add-Step @{ Id = 'B.dsofficial.kl-iq2xxs'; Run = 'B'; Area = 'ds-official'; Phase = 'model'; NeedIdle = $false; Needs = @('step:B.dsofficial.score-official', 'step:B.dsofficial.score-iq2xxs'); Guide = 'ds-official.md §5(b) "Pass" (perplexity <= 1.02x: read it)'
    MinFreeRamGiB = 4; Pass = { param($t, $x) P-Kl $t $x 75 0.5 }
    Cmds = @((New-Cmd 'python' @('terminal\tools\quant_quality.py', 'compare', (PathJoin $Rdo 'official.tsv'), (PathJoin $Rdo 'iq2xxs.tsv'), '--segments') (PathJoin $Rdo 'kl-official-vs-iq2xxs.txt'))) }
Add-Step @{ Id = 'B.dsofficial.score-exact'; Run = 'B'; Area = 'ds-official'; Phase = 'model'; Needs = ($dsNeeds + @('step:B.dsofficial.score-prep')); Guide = 'ds-official.md §5(c)'
    MinFreeMiB = 30000; MinFreeRamGiB = 160; TimeoutMin = 240; Env = @{ DS4_FP8_PREFILL = 'exact' }; Pass = { param($t, $x) P-Info $t $x }
    Cmds = @((New-Cmd $EXEo (@('--model', $GG, '--engram', $EG) + $scoreArgs + @('--score-out', (PathJoin $Rdo 'official-exact.tsv'))) (PathJoin $Rdo 'score-official-exact.stdout.txt') (PathJoin $Rdo 'score-official-exact.log'))) }
Add-Step @{ Id = 'B.dsofficial.kl-exact'; Run = 'B'; Area = 'ds-official'; Phase = 'model'; NeedIdle = $false; Needs = @('step:B.dsofficial.score-official', 'step:B.dsofficial.score-exact'); Guide = 'ds-official.md §5(c)'
    MinFreeRamGiB = 4; Pass = { param($t, $x) P-Kl $t $x 99.5 0.001 }
    Cmds = @((New-Cmd 'python' @('terminal\tools\quant_quality.py', 'compare', (PathJoin $Rdo 'official.tsv'), (PathJoin $Rdo 'official-exact.tsv')) (PathJoin $Rdo 'kl-auto-vs-exact.txt'))) }
Add-Manual 'B.dsofficial.download-launcher' 'B' 'ds-official' 'model' 'ds-official.md §1(a)' 'alternative to B.dsofficial.download: strata launch --family deepseek41 --model Official-FP8 --yes --no-tui (downloads and repacks with the released launcher)'
Add-Manual 'B.dsofficial.summary' 'B' 'ds-official' 'model' 'ds-official.md "Files to save" (summary.md)' 'write summary.md: download/repack time, VRAM/RAM/SSD GiB, prefill/decode tok/s with and without DSpark, SSD MB/s (ssd-*.csv), perplexity and agreement'

# ============ ds-perf.md (Runs A, B, C) ============
$EXEp = RepoPath 'build\dsv41-bm\strata-dsv41.exe'
$Mp = KS 'DsPerfM'; $Ep = KS 'DsPerfE'
$RpA = AD 'A' 'ds-perf'; $RpB = AD 'B' 'ds-perf'; $RpC = AD 'C' 'ds-perf'
$hostCmds = @()
foreach ($t in 'ds4_q10_test', 'ds4_drives_test', 'ds4_mx_tier_test', 'ds4_sched_test', 'ds4_rules_test', 'ds4_chunk_unwind_test') {
    $hostCmds += (New-Cmd (RepoPath "build\dsv41-bm\$t.exe") @() (PathJoin $RpA 'bm-host-tests.txt') -Continue -Tag "$t exit")
}
Add-Step @{ Id = 'A.dsperf.host-tests'; Run = 'A'; Area = 'ds-perf'; Phase = 'correct'; Needs = @('build.dsv41-bm'); Guide = 'ds-perf.md "Build (all runs)" (host tests)'
    MinFreeRamGiB = 4; ClearEnv = @('DS4_'); Cmds = $hostCmds
    Pass = { param($t, $x) $bad = @([regex]::Matches($t, '(?m)^(\S+) exit (-?\d+)\s*$') | Where-Object { $_.Groups[2].Value -ne '0' }); if ($bad.Count -gt 0) { return "FAIL: $($bad[0].Value.Trim())" }; return 'PASS: every host test exit 0' } }
Add-Step @{ Id = 'A.dsperf.V1d'; Run = 'A'; Area = 'ds-perf'; Phase = 'correct'; Needs = @('build.dsv41-bm'); Guide = 'ds-perf.md BM-V1d'
    MinFreeRamGiB = 2; ClearEnv = @('DS4_')
    Pass = { param($t, $x) $r = P-Default $t $x; if ($r -ne 'PASS') { return $r }; $p = First-Match $t '(?i)^.*picked.*$'; return "PASS: $p" }
    Cmds = @((New-Cmd (RepoPath 'build\dsv41-bm\ds4_mx_tier_test.exe') @() (PathJoin $RpA 'runA-mx-tier.txt'))) }
Add-Step @{ Id = 'A.dsperf.R23'; Run = 'A'; Area = 'ds-perf'; Phase = 'correct'; Needs = @('build.dsv41-bm'); Guide = 'ds-perf.md BM-R20 / BM-R23'
    MinFreeMiB = 1024; MinFreeRamGiB = 2; ClearEnv = @('DS4_'); Pass = { param($t, $x) P-Has $t $x '\[PASS\] BM-R23.*byte for byte' '[PASS] BM-R23 ... byte for byte' }
    Cmds = @((New-Cmd (RepoPath 'build\dsv41-bm\ds4_q10_cuda_test.exe') @('--route') (PathJoin $RpA 'runA-route.txt'))) }
Add-Step @{ Id = 'A.dsperf.R20'; Run = 'A'; Area = 'ds-perf'; Phase = 'bench'; Needs = @('build.dsv41-bm'); Guide = 'ds-perf.md BM-R20 / BM-R23'
    MinFreeMiB = 2048; MinFreeRamGiB = 2; ClearEnv = @('DS4_'); Pass = { param($t, $x) P-Has $t $x '\[PASS\] BM-R20.*byte for byte' '[PASS] BM-R20 ... byte for byte' }
    Cmds = @((New-Cmd (RepoPath 'build\dsv41-bm\ds4_q10_cuda_test.exe') @('--attn-lean', '--bench') (PathJoin $RpA 'runA-attn-lean.txt'))) }
$dsPerfNeeds = @('build.dsv41-bm', 'step:prep.dsperf-ids', 'file:DsPerfM', 'file:DsPerfE')
foreach ($p in '4k', '32k') {
    foreach ($arm in 'base', 'lean', 'route', 'both') {
        $envA = @{ DS4_NO_EOS = '1' }
        if ($arm -eq 'lean' -or $arm -eq 'both') { $envA.DS4_ATTN_LEAN = '1' }
        if ($arm -eq 'route' -or $arm -eq 'both') { $envA.DS4_ROUTE_WARP = '1' }
        Add-Step @{ Id = "A.dsperf.$p-$arm"; Run = 'A'; Area = 'ds-perf'; Phase = 'model'; Needs = $dsPerfNeeds; Guide = 'ds-perf.md BM-R20 / BM-R23 (model A/B)'
            MinFreeMiB = 28000; MinFreeRamGiB = 120; TimeoutMin = 90; ClearEnv = @('DS4_'); Env = $envA; Pass = { param($t, $x) P-Info $t $x '^.*decode:.*$' }
            Cmds = @((New-Cmd $EXEp @('--model', $Mp, '--engram', $Ep, '--ids', "@$(PathJoin $BmDir "ids$p.txt")", '--n', '128', '--max-context', '40960') (PathJoin $RpA "runA-$p-$arm.ids") (PathJoin $RpA "runA-$p-$arm.log"))) }
    }
}
Add-Step @{ Id = 'A.dsperf.ids-cmp'; Run = 'A'; Area = 'ds-perf'; Phase = 'model'; NeedIdle = $false; Needs = @('step:A.dsperf.4k-base', 'step:A.dsperf.32k-base'); Guide = 'ds-perf.md BM-R20 / BM-R23 "Pass" (fc.exe /b, every arm = base)'
    Pass = { param($t, $x) P-Cmp $t $x }
    Cmds = @((New-PsCmd -Desc 'byte-compare every runA-<p>-<arm>.ids with base (fc.exe /b equivalent)' -Out (PathJoin $RpA 'runA-ids-compare.txt') -Data @{ d = $RpA } -Script {
                param($d) foreach ($p in '4k', '32k') { foreach ($arm in 'lean', 'route', 'both') { Compare-Bytes (PathJoin $d.d "runA-$p-base.ids") (PathJoin $d.d "runA-$p-$arm.ids") } } })) }
Add-Manual 'A.dsperf.download' 'A' 'ds-perf' 'model' 'ds-perf.md "Model files and prompts"' 'IQ2_XXS (129 GiB) if the box lacks it: hf download ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF --include "*IQ2_XXS*" --local-dir D:\models\dsv41-iq2xxs; set DsPerfM / DsPerfE'
# Run B (d = $true: also Run D, EXTERNAL_COMPARISON.md "Start here" item 10: DS4_STORE_POLICY=1 vs the default, DS4_READ_SPLIT 2/4,
# DS4_STORE_THREADS 8/16; 8 is the engine default (ds4_model.cu), so base is the 8 arm)
$runB = @(
    @{ n = 'base0'; e = @{ DS4_STORE_DRIVE_STATS = '0' } }, @{ n = 'base'; e = @{}; d = $true }, @{ n = 'thr4'; e = @{ DS4_STORE_THREADS = '4' } },
    @{ n = 'thr16'; e = @{ DS4_STORE_THREADS = '16' }; d = $true }, @{ n = 'thr32'; e = @{ DS4_STORE_THREADS = '32' } }, @{ n = 'split2'; e = @{ DS4_READ_SPLIT = '2' }; d = $true },
    @{ n = 'split4'; e = @{ DS4_READ_SPLIT = '4' }; d = $true }, @{ n = 't16s4'; e = @{ DS4_STORE_THREADS = '16'; DS4_READ_SPLIT = '4' } }, @{ n = 'ahead'; e = @{ DS4_AHEAD = '1' } },
    @{ n = 'warmst'; e = @{ DS4_WARM_STORE = '1' } }, @{ n = 'nowarm'; e = @{ DS4_WARM_GB = '0' } }, @{ n = 'prio'; e = @{ DS4_IO_PRIO = '1' } },
    @{ n = 'lfu'; e = @{ DS4_STORE_POLICY = '1' }; d = $true }, @{ n = 'iostat'; e = @{ DS4_IO_STATS = '1' } },
    @{ n = 'mirror'; e = @{ DS4_STORE_MIRROR = (KS 'DsPerfMirror') }; k = 'DsPerfMirror' },
    @{ n = 'mir-t16'; e = @{ DS4_STORE_MIRROR = (KS 'DsPerfMirror'); DS4_STORE_THREADS = '16' }; k = 'DsPerfMirror' },
    @{ n = 'pcache'; e = @{}; cache = '0' })
foreach ($b in $runB) {
    $envB = @{ DS4_NO_EOS = '1'; DS4_STORE_LOG = '32'; DS4_STORE_DRIVE_STATS = '1' }
    foreach ($k in $b.e.Keys) { $envB[$k] = $b.e[$k] }
    $needsB = $dsPerfNeeds
    if ($b.ContainsKey('k')) { $needsB = $needsB + @("file:$($b.k)") }
    $cache = '40'; if ($b.ContainsKey('cache')) { $cache = $b.cache }
    $ram = 60; if ($cache -eq '0') { $ram = 120 }
    $runsB = @('B'); $noteB = ''
    if ($b.ContainsKey('d')) { $runsB = @('B', 'D'); $noteB = 'also Run D (EXTERNAL_COMPARISON.md "Start here" item 10 env sweep); output stays in runB\ds-perf' }
    Add-Step @{ Id = "B.dsperf.$($b.n)"; Runs = $runsB; Area = 'ds-perf'; Phase = 'model'; Needs = $needsB; Guide = 'ds-perf.md "Run B"'; Note = $noteB
        MinFreeMiB = 28000; MinFreeRamGiB = $ram; TimeoutMin = 120; ClearEnv = @('DS4_'); Env = $envB; Pass = { param($t, $x) P-Info $t $x '^.*expert reads:.*$' }
        Cmds = @((New-Cmd $EXEp @('--model', $Mp, '--engram', $Ep, '--ids', "@$ids4k", '--n', '256', '--ssd-cache', $cache, '-v') (PathJoin $RpB "runB-$($b.n).ids") (PathJoin $RpB "runB-$($b.n).log"))) }
}
Add-Step @{ Id = 'B.dsperf.ids-cmp'; Runs = @('B', 'D'); Area = 'ds-perf'; Phase = 'model'; NeedIdle = $false; Needs = @('step:B.dsperf.base'); Guide = 'ds-perf.md "Run B" "Pass / decide" (every arm = base)'
    Pass = { param($t, $x) P-Cmp $t $x }
    Cmds = @((New-PsCmd -Desc 'byte-compare every runB-*.ids with runB-base.ids' -Out (PathJoin $RpB 'runB-ids-compare.txt') -Data @{ d = $RpB } -Script {
                param($d) $base = PathJoin $d.d 'runB-base.ids'
                foreach ($f in (Get-ChildItem $d.d -Filter 'runB-*.ids' | Where-Object { $_.Name -ne 'runB-base.ids' })) { Compare-Bytes $base $f.FullName } })) }
Add-Manual 'B.dsperf.mirror-copy' 'B' 'ds-perf' 'model' 'ds-perf.md "Run B" (BM-S4a)' 'copy the shards to a second drive first: robocopy D:\models\dsv41-iq2xxs E:\dsv41-iq2xxs *IQ2_XXS* /J; then set DsPerfMirror'
Add-Manual 'B.dsperf.diskspd' 'B' 'ds-perf' 'model' 'ds-perf.md "Run B" (save)' 'diskspd / CrystalDiskMark numbers per drive, if at hand'
Add-Manual 'B.dsperf.official' 'B' 'ds-perf' 'model' 'ds-perf.md "Model files and prompts"' 'the same Run B commands with the official-precision repack (GGUF-format packs only)'
# Run C
Add-Step @{ Id = 'C.dsperf.cuda-test'; Run = 'C'; Area = 'ds-perf'; Phase = 'correct'; Needs = @('build.dsv41-bm'); Guide = 'ds-perf.md "Run C" (kernel parity)'
    MinFreeMiB = 2048; MinFreeRamGiB = 4; ClearEnv = @('DS4_')
    Cmds = @((New-Cmd (RepoPath 'build\dsv41-bm\ds4_q10_cuda_test.exe') @() (PathJoin $RpC 'runC-cuda-test.txt'))) }
Add-Step @{ Id = 'C.dsperf.V4b'; Run = 'C'; Area = 'ds-perf'; Phase = 'bench'; Needs = @('build.dsv41-bm'); Guide = 'ds-perf.md "Run C" BM-V4b'
    MinFreeMiB = 2048; MinFreeRamGiB = 4; ClearEnv = @('DS4_')
    Pass = { param($t, $x) $r = P-Default $t $x; if ($r -ne 'PASS') { return $r }; if ($t -match '\[PASS\] BM-V4b mx_set_tc70') { return 'PASS: [PASS] BM-V4b ... byte for byte' }; return 'FAIL: no "[PASS] BM-V4b mx_set_tc70" line' }
    Cmds = @((New-Cmd (RepoPath 'build\dsv41-bm\ds4_q10_cuda_test.exe') @('--moe884', '--bench') (PathJoin $RpC 'runC-moe884.txt'))) }
Add-Step @{ Id = 'C.dsperf.V4a'; Run = 'C'; Area = 'ds-perf'; Phase = 'bench'; Needs = @('build.dsv41-bm'); Guide = 'ds-perf.md "Run C" BM-V4a'
    MinFreeMiB = 4096; MinFreeRamGiB = 4; ClearEnv = @('DS4_')
    Pass = { param($t, $x) $r = P-Default $t $x; if ($r -ne 'PASS') { return $r }; if ($t -match '\[PASS\] BM-V4a sparse_attn_wmma70') { return 'PASS: [PASS] BM-V4a lines, no [FAIL]' }; return 'FAIL: no "[PASS] BM-V4a sparse_attn_wmma70" line' }
    Cmds = @((New-Cmd (RepoPath 'build\dsv41-bm\ds4_q10_cuda_test.exe') @('--attn70', '--bench') (PathJoin $RpC 'runC-attn70.txt'))) }
foreach ($p in '16k', '32k') {
    foreach ($arm in 'base', 'moe', 'attn', 'both', 'split') {
        $envC = @{ DS4_NO_EOS = '1' }
        if ($arm -eq 'moe' -or $arm -eq 'both') { $envC.DS4_MOE884 = '1' }
        if ($arm -eq 'attn' -or $arm -eq 'both') { $envC.DS4_ATTN_WMMA70 = '1' }
        if ($arm -eq 'split') { $envC.DS4_ATTN_SPLIT = '1' }
        Add-Step @{ Id = "C.dsperf.$p-$arm"; Run = 'C'; Area = 'ds-perf'; Phase = 'model'; Needs = $dsPerfNeeds; Guide = 'ds-perf.md "Run C" (model A/B)'
            MinFreeMiB = 28000; MinFreeRamGiB = 120; TimeoutMin = 90; ClearEnv = @('DS4_'); Env = $envC; Pass = { param($t, $x) P-Info $t $x '^.*prompt:.*$' }
            Cmds = @((New-Cmd $EXEp @('--model', $Mp, '--engram', $Ep, '--ids', "@$(PathJoin $BmDir "ids$p.txt")", '--n', '64', '--max-context', '40960', '-v') (PathJoin $RpC "runC-$p-$arm.ids") (PathJoin $RpC "runC-$p-$arm.log"))) }
    }
}
Add-Step @{ Id = 'C.dsperf.ids-cmp'; Run = 'C'; Area = 'ds-perf'; Phase = 'model'; NeedIdle = $false; Needs = @('step:C.dsperf.16k-base', 'step:C.dsperf.32k-base'); Guide = 'ds-perf.md "Run C" "Pass / decide"'
    Pass = { param($t, $x) if ($t -match 'DIFFERENT|MISSING') { return "FAIL: $(First-Match $t '^.*(DIFFERENT|MISSING).*$')" }; return 'PASS: moe identical, attn holds 32 tokens (split: read the file)' }
    Cmds = @((New-PsCmd -Desc 'moe = base byte for byte; attn first 32 tokens; split first differing position' -Out (PathJoin $RpC 'runC-ids-compare.txt') -Data @{ d = $RpC } -Script {
                param($d)
                foreach ($p in '16k', '32k') {
                    $base = PathJoin $d.d "runC-$p-base.ids"
                    if (Test-Path (PathJoin $d.d "runC-$p-moe.ids")) { Compare-Bytes $base (PathJoin $d.d "runC-$p-moe.ids") }
                    foreach ($arm in 'attn', 'both') { $f = PathJoin $d.d "runC-$p-$arm.ids"; if (Test-Path $f) { Compare-IdLists (Get-Ids $base) (Get-Ids $f) "runC-$p-base.ids" "runC-$p-$arm.ids" 32 } }
                    $f = PathJoin $d.d "runC-$p-split.ids"; if (Test-Path $f) { (Compare-IdLists (Get-Ids $base) (Get-Ids $f) "runC-$p-base.ids" "runC-$p-split.ids" 0) -replace '^DIFFERENT', 'INFO split' }
                } })) }
Add-Manual 'C.dsperf.official' 'C' 'ds-perf' 'model' 'ds-perf.md "Run C" (model A/B)' 'the 16K/32K A/B on the official-precision model, which decides DS4_MOE884'

# ============ ling32-glimmer.md (Run A) ============
$Rl = AD 'A' 'ling32-glimmer'
$L32 = KS 'L32'; $MTP = KS 'MTP'
$L32EXE = RepoPath 'build-bm-l32\strata-ling32.exe'
$passCtest = { param($t, $x) $e = Test-Exits $x; if ($e -ne '') { return "FAIL: ctest $e" }; return "PASS: $(First-Match $t '^.*tests passed.*$')" }
Add-Step @{ Id = 'A.l32.V1b.ctest'; Run = 'A'; Area = 'ling32-glimmer'; Phase = 'correct'; Needs = @('build.l32'); Guide = 'ling32-glimmer.md step 1'
    MinFreeMiB = 1024; MinFreeRamGiB = 4; Pass = $passCtest
    Cmds = @((New-Cmd 'ctest' @('--test-dir', 'build-bm-l32', '-R', 'ling32_cpu_expert|ling32_tier_planner|ling32_reader|ling32_codec', '--output-on-failure') (PathJoin $Rl 'v1b-ctest.txt'))) }
Add-Step @{ Id = 'A.l32.V1b.cpu-bench'; Run = 'A'; Area = 'ling32-glimmer'; Phase = 'bench'; Needs = @('build.l32'); Guide = 'ling32-glimmer.md step 1'
    MinFreeRamGiB = 4
    Cmds = @((New-Cmd (RepoPath 'build-bm-l32\ling32_cpu_expert_simd_test.exe') @('bench') (PathJoin $Rl 'v1b-cpu-bench.txt'))) }
Add-Step @{ Id = 'A.gl.V1b.cpu-ffn'; Run = 'A'; Area = 'ling32-glimmer'; Phase = 'correct'; Needs = @('build.gl'); Guide = 'ling32-glimmer.md step 1'
    MinFreeMiB = 512; MinFreeRamGiB = 4
    Cmds = @((New-Cmd (RepoPath 'build-bm-gl\glimmer_unit_tests.exe') @('--filter', 'test_cpu_ffn') (PathJoin $Rl 'v1b-glimmer-cpu-ffn.txt'))) }
Add-Step @{ Id = 'A.gl.V1b.cpu-ffn-avx512'; Run = 'A'; Area = 'ling32-glimmer'; Phase = 'correct'; Needs = @('build.gl'); Guide = 'ling32-glimmer.md step 1'
    MinFreeMiB = 512; MinFreeRamGiB = 4; Env = @{ STRATA_GLIMMER_CPU_SIMD = 'avx512' }
    Cmds = @((New-Cmd (RepoPath 'build-bm-gl\glimmer_unit_tests.exe') @('--filter', 'test_cpu_ffn') (PathJoin $Rl 'v1b-glimmer-cpu-ffn-avx512.txt'))) }
Add-Step @{ Id = 'A.l32.V3.parity'; Run = 'A'; Area = 'ling32-glimmer'; Phase = 'correct'; Needs = @('build.l32'); Guide = 'ling32-glimmer.md step 2'
    MinFreeMiB = 2048; MinFreeRamGiB = 4
    Cmds = @((New-Cmd (RepoPath 'build-bm-l32\ling32_v3_test.exe') @() (PathJoin $Rl 'v3-parity.txt'))) }
Add-Step @{ Id = 'A.l32.V3.ctest-default'; Run = 'A'; Area = 'ling32-glimmer'; Phase = 'correct'; Needs = @('build.l32'); Guide = 'ling32-glimmer.md step 2'
    MinFreeMiB = 1024; MinFreeRamGiB = 4; Pass = $passCtest
    Cmds = @((New-Cmd 'ctest' @('--test-dir', 'build-bm-l32', '-R', 'ling32_kernel_test|ling32_model_test|ling32_forward_test', '--output-on-failure') (PathJoin $Rl 'v3-ctest-default.txt'))) }
Add-Step @{ Id = 'A.l32.V3.ctest-v3chain'; Runs = @('A', 'D'); Area = 'ling32-glimmer'; Phase = 'correct'; Needs = @('build.l32'); Guide = 'ling32-glimmer.md step 2; batch2-ling32.md l32.BM2-5l.ctest-v3'
    MinFreeMiB = 1024; MinFreeRamGiB = 4; Env = @{ STRATA_L32_V3 = '2' }; Pass = $passCtest
    Note = 'also Run D: batch2-ling32.md l32.BM2-5l.ctest-v3 is this exact command and env (V3 now decodes S4 with LOP3); output stays in runA\ling32-glimmer'
    Cmds = @((New-Cmd 'ctest' @('--test-dir', 'build-bm-l32', '-R', 'ling32_forward_test|ling32_model_test', '--output-on-failure') (PathJoin $Rl 'v3-ctest-v3chain.txt'))) }
Add-Step @{ Id = 'A.l32.V3.ctest-v3model'; Run = 'A'; Area = 'ling32-glimmer'; Phase = 'correct'; Needs = @('build.l32'); Guide = 'ling32-glimmer.md step 2'
    MinFreeMiB = 1024; MinFreeRamGiB = 4; Env = @{ STRATA_L32_V3 = '1' }; Pass = $passCtest
    Cmds = @((New-Cmd 'ctest' @('--test-dir', 'build-bm-l32', '-R', 'ling32_kernel_test|ling32_forward_test', '--output-on-failure') (PathJoin $Rl 'v3-ctest-v3model.txt'))) }
foreach ($v in '0', '2', '1') {
    foreach ($w in 'gemm', 'moe') {
        Add-Step @{ Id = "A.l32.V3.bench-$w-v$v"; Run = 'A'; Area = 'ling32-glimmer'; Phase = 'bench'; Needs = @('build.l32'); Guide = 'ling32-glimmer.md step 3'
            MinFreeMiB = 4096; MinFreeRamGiB = 4; Env = @{ STRATA_L32_V3 = $v }
            Cmds = @((New-Cmd (RepoPath 'build-bm-l32\ling32_bench.exe') @($w) (PathJoin $Rl "v3-bench-$w-v$v.txt"))) }
    }
}
Add-Step @{ Id = 'A.l32.S5d.planner-test'; Run = 'A'; Area = 'ling32-glimmer'; Phase = 'correct'; Needs = @('build.l32'); Guide = 'ling32-glimmer.md step 5 (planner ctest)'
    MinFreeRamGiB = 2; Pass = $passCtest
    Cmds = @((New-Cmd 'ctest' @('--test-dir', 'build-bm-l32', '-R', 'ling32_tier_planner_test', '--output-on-failure') (PathJoin $Rl 's5d-planner-test.txt'))) }
$l32Needs = @('build.l32', 'file:L32', 'step:prep.l32-tokens')
$passGen = { param($t, $x) $e = Test-Exits $x; if ($e -ne '') { return "FAIL: $e" }; $g = First-Match $t '^.*generated \d+ tokens.*$'; if ($g -ne '') { return "INFO: $g" }; return 'INFO: finished; read prefill / generated lines' }
Add-Step @{ Id = 'A.l32.V3.selfcheck'; Run = 'A'; Area = 'ling32-glimmer'; Phase = 'model'; Needs = @('build.l32', 'file:L32'); Guide = 'ling32-glimmer.md step 4'
    MinFreeMiB = 4096; MinFreeRamGiB = 16; TimeoutMin = 60
    Cmds = @((New-Cmd $L32EXE @('--selfcheck', $L32) (PathJoin $Rl 'v3-selfcheck.txt'))) }
foreach ($v in '0', '2', '1') {
    Add-Step @{ Id = "A.l32.V3.e2e-4k-v$v"; Run = 'A'; Area = 'ling32-glimmer'; Phase = 'model'; Needs = $l32Needs; Guide = 'ling32-glimmer.md step 4'
        MinFreeMiB = 28000; MinFreeRamGiB = 100; TimeoutMin = 60; Env = @{ STRATA_L32_V3 = $v }; Pass = $passGen
        Cmds = @((New-Cmd $L32EXE @('--model', $L32, '--tokens', $tok4k, '--gen', '64', '--temp', '0', '--profile') (PathJoin $Rl "v3-e2e-4k-v$v.txt"))) }
    Add-Step @{ Id = "A.l32.V3.e2e-16k-v$v"; Run = 'A'; Area = 'ling32-glimmer'; Phase = 'model'; Needs = $l32Needs; Guide = 'ling32-glimmer.md step 4'
        MinFreeMiB = 28000; MinFreeRamGiB = 100; TimeoutMin = 90; Env = @{ STRATA_L32_V3 = $v }; Pass = $passGen
        Cmds = @((New-Cmd $L32EXE @('--model', $L32, '--tokens', $tok16k, '--ctx', '20480', '--gen', '64', '--temp', '0', '--profile') (PathJoin $Rl "v3-e2e-16k-v$v.txt"))) }
}
$genCmp = { param($d) foreach ($pair in $d.pairs) { Compare-IdLists (Get-GenIds $pair[0]) (Get-GenIds $pair[1]) (Split-Path $pair[0] -Leaf) (Split-Path $pair[1] -Leaf) 0 } }
Add-Step @{ Id = 'A.l32.V3.gen-cmp'; Run = 'A'; Area = 'ling32-glimmer'; Phase = 'model'; NeedIdle = $false; Needs = @('step:A.l32.V3.e2e-4k-v0', 'step:A.l32.V3.e2e-4k-v2'); Guide = 'ling32-glimmer.md step 4 "Pass" (v2 GEN ids = v0)'
    Pass = { param($t, $x) P-Cmp $t $x }
    Cmds = @((New-PsCmd -Desc 'GEN: ids of v2 vs v0 (4k, 16k)' -Script $genCmp -Out (PathJoin $Rl 'v3-gen-compare.txt') -Data @{ pairs = @(, @((PathJoin $Rl 'v3-e2e-4k-v0.txt'), (PathJoin $Rl 'v3-e2e-4k-v2.txt'))) + @(, @((PathJoin $Rl 'v3-e2e-16k-v0.txt'), (PathJoin $Rl 'v3-e2e-16k-v2.txt'))) })) }
Add-Manual 'A.l32.V3.v1-judge' 'A' 'ling32-glimmer' 'model' 'ling32-glimmer.md step 4 (v1)' 'compare v1 ids with v0 and an RTX-class run; judge coherence by reading'
Add-Step @{ Id = 'A.l32.S5d.plan-cap'; Run = 'A'; Area = 'ling32-glimmer'; Phase = 'model'; NeedIdle = $false; Needs = @('build.l32', 'file:L32'); Guide = 'ling32-glimmer.md step 5'
    MinFreeRamGiB = 2; TimeoutMin = 15; Pass = { param($t, $x) P-Has $t $x '(?i)tier C' 'tier C' }
    Cmds = @((New-Cmd $L32EXE @('--plan', $L32, '--hw-vram-gib', '32', '--hw-ram-gib', '120', '--ram-budget-gib', '63.5') (PathJoin $Rl 's5d-plan-cap.txt'))) }
Add-Step @{ Id = 'A.l32.S5d.plan-tail'; Run = 'A'; Area = 'ling32-glimmer'; Phase = 'model'; NeedIdle = $false; Needs = @('build.l32', 'file:L32'); Guide = 'ling32-glimmer.md step 5'
    MinFreeRamGiB = 2; TimeoutMin = 15; Pass = { param($t, $x) P-Has $t $x 'pageable tail' 'tier B ... pageable tail (BM-S5d)' }
    Cmds = @((New-Cmd $L32EXE @('--plan', $L32, '--hw-vram-gib', '32', '--hw-ram-gib', '120', '--ram-budget-gib', '112', '--hw-pin-gib', '63.5') (PathJoin $Rl 's5d-plan-tail.txt'))) }
Add-Step @{ Id = 'A.l32.S5d.run-tierC'; Run = 'A'; Area = 'ling32-glimmer'; Phase = 'model'; Needs = $l32Needs; Guide = 'ling32-glimmer.md step 5'
    MinFreeMiB = 28000; MinFreeRamGiB = 80; TimeoutMin = 90; Env = @{ STRATA_L32_WIN_PIN_CAP_GIB = '63.5' }; Pass = $passGen
    Cmds = @((New-Cmd $L32EXE @('--model', $L32, '--ram-budget-gib', '63.5', '--tokens', $tok4k, '--gen', '128', '--temp', '0') (PathJoin $Rl 's5d-run-tierC.txt'))) }
Add-Step @{ Id = 'A.l32.S5d.run-tail'; Run = 'A'; Area = 'ling32-glimmer'; Phase = 'model'; Needs = $l32Needs; Guide = 'ling32-glimmer.md step 5'
    MinFreeMiB = 28000; MinFreeRamGiB = 120; TimeoutMin = 90; Env = @{ STRATA_L32_WIN_PIN_CAP_GIB = '63.5'; STRATA_L32_PAGEABLE_TAIL = '1' }
    Pass = { param($t, $x) P-Has $t $x 'ordinary pages instead' 'ordinary pages instead ... pinned by registration' }
    Cmds = @((New-Cmd $L32EXE @('--model', $L32, '--ram-budget-gib', '112', '--tokens', $tok4k, '--gen', '128', '--temp', '0') (PathJoin $Rl 's5d-run-tail.txt'))) }
Add-Step @{ Id = 'A.l32.S5d.gen-cmp'; Run = 'A'; Area = 'ling32-glimmer'; Phase = 'model'; NeedIdle = $false; Needs = @('step:A.l32.S5d.run-tierC', 'step:A.l32.S5d.run-tail'); Guide = 'ling32-glimmer.md step 5 "Pass" (ids identical to tier C)'
    Pass = { param($t, $x) P-Cmp $t $x }
    Cmds = @((New-PsCmd -Desc 'GEN: ids tail vs tier C' -Script $genCmp -Out (PathJoin $Rl 's5d-gen-compare.txt') -Data @{ pairs = @(, @((PathJoin $Rl 's5d-run-tierC.txt'), (PathJoin $Rl 's5d-run-tail.txt'))) })) }
foreach ($n in '1', '2', '4') {
    Add-Step @{ Id = "A.l32.R47.nr$n"; Runs = @('A', 'D'); Area = 'ling32-glimmer'; Phase = 'model'; Needs = $l32Needs; Guide = 'ling32-glimmer.md step 6 (BM-R47)'
        MinFreeMiB = 28000; MinFreeRamGiB = 100; TimeoutMin = 60; Env = @{ STRATA_L32_S8P1_NR = $n }; Pass = $passGen
        Note = 'also Run D (EXTERNAL_COMPARISON.md "Start here" item 10: STRATA_L32_S8P1_NR 1/2/4); output stays in runA\ling32-glimmer'
        Cmds = @((New-Cmd $L32EXE @('--model', $L32, '--tokens', $tok4k, '--gen', '256', '--temp', '0') (PathJoin $Rl "r47-decode-nr$n.txt"))) }
}
Add-Step @{ Id = 'A.l32.R47.gen-cmp'; Runs = @('A', 'D'); Area = 'ling32-glimmer'; Phase = 'model'; NeedIdle = $false; Needs = @('step:A.l32.R47.nr1'); Guide = 'ling32-glimmer.md step 6 "Pass" (identical ids for nr 1, 2, 4)'
    Pass = { param($t, $x) P-Cmp $t $x }
    Cmds = @((New-PsCmd -Desc 'GEN: ids nr2, nr4 vs nr1' -Script $genCmp -Out (PathJoin $Rl 'r47-gen-compare.txt') -Data @{ pairs = @(, @((PathJoin $Rl 'r47-decode-nr1.txt'), (PathJoin $Rl 'r47-decode-nr2.txt'))) + @(, @((PathJoin $Rl 'r47-decode-nr1.txt'), (PathJoin $Rl 'r47-decode-nr4.txt'))) })) }
Add-Step @{ Id = 'A.l32.V1b.coexec-scalar'; Run = 'A'; Area = 'ling32-glimmer'; Phase = 'model'; Needs = $l32Needs; Guide = 'ling32-glimmer.md step 6 (BM-V1b end to end)'
    MinFreeMiB = 28000; MinFreeRamGiB = 100; TimeoutMin = 90; Env = @{ STRATA_L32_CPU_KERNEL = 'scalar' }; Pass = $passGen
    Cmds = @((New-Cmd $L32EXE @('--model', $L32, '--tier', 'hybrid', '--cpu-coexec', '4', '--tokens', $tok4k, '--gen', '256', '--temp', '0') (PathJoin $Rl 'v1b-coexec-scalar.txt'))) }
Add-Step @{ Id = 'A.l32.V1b.coexec-avx2'; Run = 'A'; Area = 'ling32-glimmer'; Phase = 'model'; Needs = $l32Needs; Guide = 'ling32-glimmer.md step 6 (BM-V1b end to end)'
    MinFreeMiB = 28000; MinFreeRamGiB = 100; TimeoutMin = 90; Env = @{ STRATA_L32_CPU_KERNEL = $null }; Pass = $passGen
    Cmds = @((New-Cmd $L32EXE @('--model', $L32, '--tier', 'hybrid', '--cpu-coexec', '4', '--tokens', $tok4k, '--gen', '256', '--temp', '0') (PathJoin $Rl 'v1b-coexec-avx2.txt'))) }
Add-Step @{ Id = 'A.l32.V1b.gen-cmp'; Run = 'A'; Area = 'ling32-glimmer'; Phase = 'model'; NeedIdle = $false; Needs = @('step:A.l32.V1b.coexec-scalar', 'step:A.l32.V1b.coexec-avx2'); Guide = 'ling32-glimmer.md step 6 "Pass" (identical GEN: ids)'
    Pass = { param($t, $x) P-Cmp $t $x }
    Cmds = @((New-PsCmd -Desc 'GEN: ids avx2 vs scalar' -Script $genCmp -Out (PathJoin $Rl 'v1b-coexec-gen-compare.txt') -Data @{ pairs = @(, @((PathJoin $Rl 'v1b-coexec-scalar.txt'), (PathJoin $Rl 'v1b-coexec-avx2.txt'))) })) }
Add-Manual 'A.l32.V1b.coexec-pays' 'A' 'ling32-glimmer' 'model' 'ling32-glimmer.md step 6 (BM-V1b)' 'note whether --cpu-coexec pays at all against a run without it (no command given)'
Add-Step @{ Id = 'A.l32.V2b.mtp-off'; Run = 'A'; Area = 'ling32-glimmer'; Phase = 'model'; Needs = $l32Needs; Guide = 'ling32-glimmer.md step 6 (BM-V2b)'
    MinFreeMiB = 28000; MinFreeRamGiB = 100; TimeoutMin = 90; Pass = $passGen
    Cmds = @((New-Cmd $L32EXE @('--model', $L32, '--tier', 'hybrid', '--tokens', $tok4k, '--gen', '256', '--temp', '0') (PathJoin $Rl 'v2b-mtp-off.txt'))) }
Add-Step @{ Id = 'A.l32.V2b.mtp-on'; Run = 'A'; Area = 'ling32-glimmer'; Phase = 'model'; Needs = ($l32Needs + @('file:MTP')); Guide = 'ling32-glimmer.md step 6 (BM-V2b)'
    MinFreeMiB = 28000; MinFreeRamGiB = 100; TimeoutMin = 90; Pass = { param($t, $x) P-Info $t $x '(?i)^.*accept.*$' }
    Cmds = @((New-Cmd $L32EXE @('--model', $L32, '--tier', 'hybrid', '--mtp', $MTP, '--spec', 'mtp', '--tokens', $tok4k, '--gen', '256', '--temp', '0') (PathJoin $Rl 'v2b-mtp-on.txt'))) }
foreach ($g in @(@{ n = 'q4'; k = 'GQ4' }, @{ n = 'q6'; k = 'GQ6' }, @{ n = 'q8'; k = 'GQ8' })) {
    Add-Step @{ Id = "A.gl.sweep-$($g.n)"; Run = 'A'; Area = 'ling32-glimmer'; Phase = 'model'; Needs = @("file:$($g.k)"); Guide = 'ling32-glimmer.md step 6 (glimmer builds; the guide doubts --model-path/--bench)'
        MinFreeMiB = 28000; MinFreeRamGiB = 40; TimeoutMin = 60; Pass = { param($t, $x) P-Info $t $x }
        Note = 'if strata launch rejects --model-path/--bench, run the engine directly as the earlier glimmer runs did (guide)'
        Cmds = @((New-Cmd 'strata' @('launch', '--family', 'glimmer', '--model-path', (KS $g.k), '--context', '8k', '--bench') (PathJoin $Rl "glimmer-sweep-$($g.n).txt"))) }
}
Add-Manual 'A.l32.download' 'A' 'ling32-glimmer' 'model' 'ling32-glimmer.md "Model files"' 'strata launch --family ling-3.2-air --model SQ-96 (--plan first); glimmer UD-Q4_K_XL / UD-Q6_K_XL / Q8_0; set L32, MTP, GQ4, GQ6, GQ8'

# ============ nemochonk.md (Runs A, C) ============
$NCX = RepoPath 'build-nc70\ncx.exe'; $U = KS 'NcU'
$RnA = AD 'A' 'nemochonk'; $RnC = AD 'C' 'nemochonk'
$ncNeeds = @('build.nc', 'file:NcU', 'step:prep.nc-prompts')
$wdArgs = @(); if ($null -ne (KV 'NcWinDirectFile')) { $wdArgs = @((KV 'NcWinDirectFile')) }
Add-Step @{ Id = 'A.nc.win-direct'; Run = 'A'; Area = 'nemochonk'; Phase = 'correct'; Needs = @('build.nc'); Guide = 'nemochonk.md §3 "Kernel tests first" (BM-S5e)'
    MinFreeRamGiB = 2; Note = 'scratch file = NcWinDirectFile (a path on the SSD with the packs); unset = the test uses the temp folder'
    Pass = { param($t, $x) $r = P-Has $t $x '\bPASS\b' 'PASS'; if ($r -notmatch '^PASS') { return $r }; $bufd = @(($t -split "`r?`n") | Where-Object { $_ -match '(?<!un)buffered' -and $_ -match 'case' }); if ($bufd.Count -gt 0) { return "FAIL: a case is not unbuffered: $($bufd[0].Trim())" }; return 'PASS' }
    Cmds = @((New-Cmd (RepoPath 'build-nc70\ncx_win_direct_test.exe') $wdArgs (PathJoin $RnA 'win_direct_test.txt'))) }
$passV70 = { param($t, $x) P-Has $t $x 'v70test PASS' 'v70test PASS' }
Add-Step @{ Id = 'A.nc.v70test'; Run = 'A'; Area = 'nemochonk'; Phase = 'correct'; Needs = @('build.nc'); Guide = 'nemochonk.md §3 "Kernel tests first" (N1 part is Run A)'
    MinFreeMiB = 2048; MinFreeRamGiB = 4; Pass = $passV70
    Cmds = @((New-Cmd $NCX @('v70test') (PathJoin $RnA 'v70test.txt'))) }
Add-Step @{ Id = 'C.nc.v70test'; Run = 'C'; Area = 'nemochonk'; Phase = 'correct'; Needs = @('build.nc'); Guide = 'nemochonk.md §3 (V5a / V5b lines; Run C files: v70test.txt)'
    MinFreeMiB = 2048; MinFreeRamGiB = 4; Pass = $passV70
    Cmds = @((New-Cmd $NCX @('v70test') (PathJoin $RnC 'v70test.txt'))) }
function NcGolden([string]$id, [string]$run, [string]$R, [string]$dir, [hashtable]$envs, [string[]]$extra, [string]$guide, [int]$ram = 60) {
    $logName = "$dir.log"
    Add-Step @{ Id = $id; Run = $run; Area = 'nemochonk'; Phase = 'model'; Needs = $ncNeeds; Guide = $guide; MinFreeMiB = 28000; MinFreeRamGiB = $ram; TimeoutMin = 120; Env = $envs
        Pass = { param($t, $x) P-Info $t $x '^.*\[ncx\].*$' }
        Cmds = @((New-Cmd $NCX (@('golden', '--model', $U, '--prompts', $AbPrompts, '--out', (PathJoin $R $dir), '--ctx', '8192', '--tmax', '1024') + $extra) (PathJoin $R "$dir.stdout.txt") (PathJoin $R $logName))) }
}
function NcBench([string]$id, [string]$run, [string]$R, [string]$name, [hashtable]$envs, [string[]]$bargs, [string]$guide, [int]$ram = 60) {
    Add-Step @{ Id = $id; Run = $run; Area = 'nemochonk'; Phase = 'model'; Needs = $ncNeeds; Guide = $guide; MinFreeMiB = 28000; MinFreeRamGiB = $ram; TimeoutMin = 90; Env = $envs
        Pass = { param($t, $x) P-Info $t $x '^.*decode_tok_s.*$' }
        Cmds = @((New-Cmd $NCX (@('bench', '--model', $U, '--prompts', $AbPrompts) + $bargs) (PathJoin $R "$name.json") (PathJoin $R "$name.log"))) }
}
function NcCmp([string]$id, [string]$run, [string]$R, [string]$base, [string]$new, [string]$json, [string]$mode, [string[]]$needs, [string]$guide) {
    $cargs = @('-I', 'engine\tests\nemochonk\ncx_golden_cmp.py', (PathJoin $R $base), (PathJoin $R $new))
    if ($json -ne '') { $cargs += @('--json', (PathJoin $R $json)) }
    if ($mode -eq 'identity') {
        $pass = { param($t, $x) if ($x.Count -gt 0 -and $x[-1] -eq 0) { return 'PASS: golden byte-identical (ncx_golden_cmp exit 0)' }; if ($x.Count -gt 0 -and $x[-1] -eq 1) { return 'FAIL: golden differs (exit 1)' }; return "FAIL: ncx_golden_cmp exit $($x[-1])" }
    }
    else {
        $pass = { param($t, $x, $s)
            $j = $s.CmpJson
            if ($x.Count -gt 0 -and $x[-1] -eq 2) { return 'FAIL: ncx_golden_cmp usage / missing files (exit 2)' }
            if ($j -ne '' -and (Test-Path $j)) {
                try { $o = Get-Content -Raw $j | ConvertFrom-Json; $tot = $o.total; if ($null -eq $tot) { $tot = $o }
                    $a = [double]$tot.top1_agree_pct; $k = [double]$tot.kl_mean
                    if ($a -ge 99.5 -and $k -le 0.002) { return "PASS: top-1 $a% KL mean $k" }; return "FAIL: top-1 $a% KL mean $k (need >= 99.5% and <= 2e-3)" } catch { }
            }
            return 'INFO: read the report (pass: top-1 >= 99.5%, KL mean <= 2e-3)' }
    }
    $cj = ''; if ($json -ne '') { $cj = (PathJoin $R $json) }
    $outName = $json; if ($outName -eq '') { $outName = "$new.cmp.json" }
    Add-Step @{ Id = $id; Run = $run; Area = 'nemochonk'; Phase = 'model'; NeedIdle = $false; Needs = $needs; Guide = $guide; MinFreeRamGiB = 2; Pass = $pass; CmpJson = $cj
        Cmds = @((New-Cmd 'python' $cargs (PathJoin $R (($outName -replace '\.json$', '') + '.txt')))) }
}
$b4096 = @('--ids', '4096', '--gen', '128', '--ctx', '8192')
foreach ($rr in @(@{ run = 'A'; dir = $RnA }, @{ run = 'C'; dir = $RnC })) {
    NcGolden "$($rr.run).nc.base-golden" $rr.run $rr.dir 'base' @{} @() 'nemochonk.md §2 (baseline once per run, no switch set)'
    NcBench "$($rr.run).nc.base-bench" $rr.run $rr.dir 'base_bench' @{} $b4096 'nemochonk.md §2 (baseline once per run)'
}
# BM-S5e
NcGolden 'A.nc.S5e.base-golden' 'A' $RnA 's5e_base_golden' @{} @('--ram-gib', '24') 'nemochonk.md BM-S5e ("the baseline golden for this item with the same --ram-gib 24")' 30
NcBench 'A.nc.S5e.off' 'A' $RnA 's5e_off' @{ NCX_WIN_DIRECT = $null } @('--ids', '4096', '--gen', '256', '--ctx', '8192', '--ram-gib', '24') 'nemochonk.md BM-S5e' 30
NcBench 'A.nc.S5e.on' 'A' $RnA 's5e_on' @{ NCX_WIN_DIRECT = '1' } @('--ids', '4096', '--gen', '256', '--ctx', '8192', '--ram-gib', '24') 'nemochonk.md BM-S5e' 30
NcGolden 'A.nc.S5e.golden' 'A' $RnA 's5e_golden' @{ NCX_WIN_DIRECT = '1' } @('--ram-gib', '24') 'nemochonk.md BM-S5e' 30
NcCmp 'A.nc.S5e.cmp' 'A' $RnA 's5e_base_golden' 's5e_golden' 's5e.cmp.json' 'identity' @('step:A.nc.S5e.base-golden', 'step:A.nc.S5e.golden') 'nemochonk.md BM-S5e "Pass / flip"'
Add-Manual 'A.nc.S5e.cached' 'A' 'nemochonk' 'model' 'nemochonk.md BM-S5e' 'watch Task Manager "Cached" memory during s5e_off / s5e_on and note it'
# BM-N1
NcGolden 'A.nc.N1.audit' 'A' $RnA 'n1_audit' @{ NCX_F16_AUDIT = '2' } @() 'nemochonk.md BM-N1'
NcGolden 'A.nc.N1.rowscale' 'A' $RnA 'n1_rowscale' @{ NCX_F16_AUDIT = $null; NCX_F16_ROWSCALE = '1' } @() 'nemochonk.md BM-N1'
NcCmp 'A.nc.N1.cmp-audit' 'A' $RnA 'base' 'n1_audit' '' 'identity' @('step:A.nc.base-golden', 'step:A.nc.N1.audit') 'nemochonk.md BM-N1 "Pass / flip"'
NcCmp 'A.nc.N1.cmp-rowscale' 'A' $RnA 'base' 'n1_rowscale' '' 'identity' @('step:A.nc.base-golden', 'step:A.nc.N1.rowscale') 'nemochonk.md BM-N1 "Pass / flip" (a difference here is the fix if the audit saw saturation)'
Add-Step @{ Id = 'A.nc.N1.audit-lines'; Run = 'A'; Area = 'nemochonk'; Phase = 'model'; NeedIdle = $false; Needs = @('step:A.nc.N1.audit'); Guide = 'nemochonk.md BM-N1 (expect 0 saturating for weights and activations)'
    Pass = { param($t, $x) $ls = @(($t -split "`r?`n") | Where-Object { $_ -match 'f16-audit' }); if ($ls.Count -eq 0) { return 'FAIL: no [ncx] f16-audit lines in n1_audit.log' }; $sat = @($ls | Where-Object { $_ -match '(\d+) saturating' -and $_ -notmatch '\b0 saturating' }); if ($sat.Count -gt 0) { return "INFO: saturating values reported (send the log): $($sat[0].Trim())" }; return 'PASS: 0 saturating' }
    Cmds = @((New-PsCmd -Desc 'extract the f16-audit lines of n1_audit.log' -Out (PathJoin $RnA 'n1_audit-lines.txt') -Data @{ f = (PathJoin $RnA 'n1_audit.log') } -Script { param($d) @(Select-String -Path $d.f -Pattern 'f16-audit' | ForEach-Object { $_.Line }) })) }
# BM-N2
Add-Step @{ Id = 'A.nc.N2.bench'; Run = 'A'; Area = 'nemochonk'; Phase = 'model'; Needs = $ncNeeds; Guide = 'nemochonk.md BM-N2'; MinFreeMiB = 28000; MinFreeRamGiB = 60; TimeoutMin = 90; Env = @{ NCX_F16_CACHE = '1' }
    Pass = { param($t, $x) P-Has $t $x 'NCX_F16_CACHE:.*trunk matrices held as FP16' 'NCX_F16_CACHE: N trunk matrices held as FP16' }
    Cmds = @((New-Cmd $NCX (@('bench', '--model', $U, '--prompts', $AbPrompts) + $b4096) (PathJoin $RnA 'n2_bench.json') (PathJoin $RnA 'n2_bench.log'))) }
NcGolden 'A.nc.N2.golden' 'A' $RnA 'n2_golden' @{ NCX_F16_CACHE = '1' } @() 'nemochonk.md BM-N2'
NcBench 'A.nc.N2.bench-t512' 'A' $RnA 'n2_bench_t512' @{ NCX_F16_CACHE = '1' } ($b4096 + @('--tmax', '512')) 'nemochonk.md BM-N2'
NcBench 'A.nc.N2.base-t512' 'A' $RnA 'base_bench_t512' @{} ($b4096 + @('--tmax', '512')) 'nemochonk.md BM-N2 ("and the base bench at --tmax 512")'
NcCmp 'A.nc.N2.cmp' 'A' $RnA 'base' 'n2_golden' 'n2.cmp.json' 'identity' @('step:A.nc.base-golden', 'step:A.nc.N2.golden') 'nemochonk.md BM-N2 "Pass / flip"'
# BM-V2c
foreach ($v in @(@{ n = 'v2c_ppdp4a'; e = @{ NCX_PP_DP4A = '1' }; x = @() }, @{ n = 'v2c_gdp4a2'; e = @{ NCX_GROUPED_DP4A = '2' }; x = @() }, @{ n = 'v2c_tmax2048'; e = @{}; x = @('--tmax', '2048') })) {
    NcBench "A.nc.V2c.$($v.n)-bench" 'A' $RnA $v.n $v.e ($b4096 + $v.x) 'nemochonk.md BM-V2c'
    $gx = @(); if ($v.x.Count -gt 0) { $gx = @('--tmax', '2048') }
    Add-Step @{ Id = "A.nc.V2c.$($v.n)-golden"; Run = 'A'; Area = 'nemochonk'; Phase = 'model'; Needs = $ncNeeds; Guide = 'nemochonk.md BM-V2c'; MinFreeMiB = 28000; MinFreeRamGiB = 60; TimeoutMin = 120; Env = $v.e
        Pass = { param($t, $x) P-Info $t $x }
        Cmds = @((New-Cmd $NCX @('golden', '--model', $U, '--prompts', $AbPrompts, '--out', (PathJoin $RnA $v.n), '--ctx', '8192', '--tmax', $(if ($gx.Count -gt 0) { '2048' } else { '1024' })) (PathJoin $RnA "$($v.n).golden.stdout.txt") (PathJoin $RnA "$($v.n).golden.log"))) }
    NcCmp "A.nc.V2c.$($v.n)-cmp" 'A' $RnA 'base' $v.n "$($v.n).cmp.json" 'tolerance' @('step:A.nc.base-golden', "step:A.nc.V2c.$($v.n)-golden") 'nemochonk.md BM-V2c (flip: prefill +5%, top-1 >= 99.5%, KL <= 2e-3)'
}
Add-Manual 'A.nc.teacher' 'A' 'nemochonk' 'model' 'nemochonk.md §2 (teacher set)' 'golden --teacher-dir <teacher> if you have the sp-fleet teacher set (reference: top-1 92.09% / KL 0.0839)'
Add-Manual 'A.nc.download' 'A' 'nemochonk' 'model' 'nemochonk.md §2' 'strata install --family nemochonk --model Ultra --yes; strata models explain nemochonk/Ultra; set NcU'
# BM-V5a / V5b (Run C)
NcBench 'C.nc.V5a.base-bench' 'C' $RnC 'v5a_base_bench' @{ NCX_PROF = '1' } $b4096 'nemochonk.md BM-V5a ("a base bench with NCX_PROF=1")'
NcBench 'C.nc.V5a.bench' 'C' $RnC 'v5a_bench' @{ NCX_GDP_WY70 = '1'; NCX_PROF = '1' } $b4096 'nemochonk.md BM-V5a'
Add-Step @{ Id = 'C.nc.V5a.golden'; Run = 'C'; Area = 'nemochonk'; Phase = 'model'; Needs = $ncNeeds; Guide = 'nemochonk.md BM-V5a'; MinFreeMiB = 28000; MinFreeRamGiB = 60; TimeoutMin = 120; Env = @{ NCX_GDP_WY70 = '1'; NCX_PROF = $null }
    Pass = { param($t, $x) P-Info $t $x }
    Cmds = @((New-Cmd $NCX @('golden', '--model', $U, '--prompts', $AbPrompts, '--out', (PathJoin $RnC 'v5a_golden'), '--ctx', '8192', '--tmax', '1024') (PathJoin $RnC 'v5a_golden.stdout.txt') (PathJoin $RnC 'v5a_golden.log'))) }
NcCmp 'C.nc.V5a.cmp' 'C' $RnC 'base' 'v5a_golden' 'v5a.cmp.json' 'tolerance' @('step:C.nc.base-golden', 'step:C.nc.V5a.golden') 'nemochonk.md BM-V5a "Pass / flip"'
$b5 = @('--ids', '4096,32768', '--gen', '64', '--ctx', '65536', '--kv', 'q8_0')
NcBench 'C.nc.V5b.off' 'C' $RnC 'v5b_off' @{} $b5 'nemochonk.md BM-V5b'
NcBench 'C.nc.V5b.on' 'C' $RnC 'v5b_on' @{ NCX_MQA_V70Q = '1' } $b5 'nemochonk.md BM-V5b'
NcGolden 'C.nc.V5b.base-q8' 'C' $RnC 'v5b_base_q8' @{} @('--kv', 'q8_0') 'nemochonk.md BM-V5b'
NcGolden 'C.nc.V5b.q8' 'C' $RnC 'v5b_q8' @{ NCX_MQA_V70Q = '1' } @('--kv', 'q8_0') 'nemochonk.md BM-V5b'
NcCmp 'C.nc.V5b.cmp' 'C' $RnC 'v5b_base_q8' 'v5b_q8' '' 'tolerance' @('step:C.nc.V5b.base-q8', 'step:C.nc.V5b.q8') 'nemochonk.md BM-V5b "Pass / flip"'

# ============ hy4-inkling.md (Runs A, B) ============
$Rh = AD 'A' 'hy4-inkling'; $RhB = AD 'B' 'hy4-inkling'
$MLAT = RepoPath 'build-hy4-70\strata-hy4-mla-test.exe'; $TCL = RepoPath 'build-hy4-70\hy4_flash_tc_legacy_test.exe'
$HY4SQ = KS 'HY4SQ'; $HY4ENG = KS 'HY4ENG'; $HY4GG = KS 'HY4GG'; $HY4PACK = KS 'HY4PACK'; $INK = KS 'INK'; $IDS = KS 'IdsTxt'
$INKEXE = RepoPath 'build-ink-70\strata-inkling.exe'
$passAll = { param($t, $x) $e = Test-Exits $x; if ($e -ne '') { return "FAIL: $e" }; if ($t -match 'ALL PASSED') { return 'PASS: ALL PASSED' }; return 'FAIL: no "ALL PASSED"' }
Add-Step @{ Id = 'A.hy4.V6.ab'; Run = 'A'; Area = 'hy4-inkling'; Phase = 'correct'; Needs = @('build.hy4'); Guide = 'hy4-inkling.md §3.1 (1)'
    MinFreeMiB = 2048; MinFreeRamGiB = 4
    Pass = { param($t, $x) $e = Test-Exits $x; if ($e -ne '') { return "FAIL: $e" }; $nan = First-Match $t '^.*\bAB\b.*(?i:nan).*$'; if ($nan -ne '') { return "FAIL: NaN in $nan" }; if ($t -match 'ALL PASSED') { return 'PASS: ALL PASSED' }; return 'FAIL: no "ALL PASSED"' }
    Cmds = @((New-Cmd $MLAT @('--sm70-ab') (PathJoin $Rh 'v6-mla-ab.txt'))) }
Add-Step @{ Id = 'A.hy4.V6.ref-native'; Run = 'A'; Area = 'hy4-inkling'; Phase = 'correct'; Needs = @('build.hy4'); Guide = 'hy4-inkling.md §3.1 (2)'
    MinFreeMiB = 2048; MinFreeRamGiB = 4; Env = @{ HY4_SM70_NATIVE = '1' }; Pass = $passAll
    Cmds = @((New-Cmd $MLAT @('--perf') (PathJoin $Rh 'v6-mla-ref-native.txt'))) }
Add-Step @{ Id = 'A.hy4.V6.ref-default'; Run = 'A'; Area = 'hy4-inkling'; Phase = 'correct'; Needs = @('build.hy4'); Guide = 'hy4-inkling.md §3.1 (2)'
    MinFreeMiB = 2048; MinFreeRamGiB = 4; Env = @{ HY4_SM70_NATIVE = '0' }; Pass = $passAll
    Cmds = @((New-Cmd $MLAT @('--perf') (PathJoin $Rh 'v6-mla-ref-default.txt'))) }
Add-Step @{ Id = 'A.hy4.V6.real-native'; Run = 'A'; Area = 'hy4-inkling'; Phase = 'model'; Needs = @('build.hy4', 'file:HY4SQ'); Guide = 'hy4-inkling.md §3.1 (3, optional)'
    MinFreeMiB = 16000; MinFreeRamGiB = 60; TimeoutMin = 60; Env = @{ HY4_SM70_NATIVE = '1' }; Pass = $passAll
    Cmds = @((New-Cmd $MLAT @('--model', $HY4SQ) (PathJoin $Rh 'v6-mla-real-native.txt'))) }
$passTcl = { param($t, $x) $e = Test-Exits $x; if ($e -ne '') { return "FAIL: $e" }; $m = @(($t -split "`r?`n") | Where-Object { $_ -match 'MLA' -and ($_ -match '\bPASS\b' -or $_ -match '\bFAIL\b') }); $bad = @($m | Where-Object { $_ -notmatch '\bPASS\b' }); if ($bad.Count -gt 0) { return "FAIL: $($bad[0].Trim())" }; if ($t -match '\[FAIL\]') { return "FAIL: $(First-Match $t '^.*\[FAIL\].*$')" }; if ($m.Count -eq 0) { return (P-Default $t $x) }; return "PASS: $($m.Count) MLA lines PASS" }
Add-Step @{ Id = 'A.hy4.R31.rowb0'; Run = 'A'; Area = 'hy4-inkling'; Phase = 'correct'; Needs = @('build.hy4'); Guide = 'hy4-inkling.md §3.2'
    MinFreeMiB = 1024; MinFreeRamGiB = 2; Env = @{ HY4_TC_DUMP = (PathJoin $Rh 'r31-rowb0.bin'); STRATA_HY4_FLASH_MLA70_ROWB = '0' }; Pass = $passTcl
    Cmds = @((New-Cmd $TCL @() (PathJoin $Rh 'r31-tc-rowb0.txt'))) }
Add-Step @{ Id = 'A.hy4.R31.rowb1'; Run = 'A'; Area = 'hy4-inkling'; Phase = 'correct'; Needs = @('build.hy4'); Guide = 'hy4-inkling.md §3.2'
    MinFreeMiB = 1024; MinFreeRamGiB = 2; Env = @{ HY4_TC_DUMP = (PathJoin $Rh 'r31-rowb1.bin'); STRATA_HY4_FLASH_MLA70_ROWB = '1' }; Pass = $passTcl
    Cmds = @((New-Cmd $TCL @() (PathJoin $Rh 'r31-tc-rowb1.txt'))) }
$passFc = { param($t, $x) if ($x.Count -gt 0 -and $x[-1] -eq 0) { return 'PASS: fc: no differences encountered' }; return "FAIL: fc exit $($x[-1])" }
Add-Step @{ Id = 'A.hy4.R31.fc'; Run = 'A'; Area = 'hy4-inkling'; Phase = 'correct'; Needs = @('step:A.hy4.R31.rowb0', 'step:A.hy4.R31.rowb1'); Guide = 'hy4-inkling.md §3.2 "Pass"'
    Pass = $passFc
    Cmds = @((New-Cmd 'fc.exe' @('/b', (PathJoin $Rh 'r31-rowb0.bin'), (PathJoin $Rh 'r31-rowb1.bin')) (PathJoin $Rh 'r31-fc.txt'))) }
Add-Step @{ Id = 'A.ink.R60'; Run = 'A'; Area = 'hy4-inkling'; Phase = 'correct'; Needs = @('build.ink-wordload'); Guide = 'hy4-inkling.md §3.3'
    MinFreeMiB = 1024; MinFreeRamGiB = 2
    Cmds = @((New-Cmd (RepoPath 'build-ink-70\ink_sk_wordload_test.exe') @('--reps', '200') (PathJoin $Rh 'r60-wordload-test.txt'))) }
Add-Step @{ Id = 'A.ink.P1.unittest'; Run = 'A'; Area = 'hy4-inkling'; Phase = 'correct'; Guide = 'hy4-inkling.md §8 (Python: the inkling packaging tests)'
    MinFreeRamGiB = 1; Pass = { param($t, $x) $e = Test-Exits $x; if ($e -ne '') { return "FAIL: unittest $e" }; return "PASS: $(First-Match $t '^(OK|Ran).*$')" }
    Cmds = @((New-Cmd 'python' @('-I', '-m', 'unittest', 'discover', '-s', 'tools/packaging/inkling') (PathJoin $Rh 'p1-unittest.txt'))) }
$hy4Needs = @('file:HY4SQ', 'file:HY4ENG', 'file:IdsTxt')
foreach ($h in @(@{ tag = 'hy4-default'; exe = (RepoPath 'build-hy4-70\strata-hy4.exe'); nat = '0'; b = 'build.hy4' }, @{ tag = 'hy4-native'; exe = (RepoPath 'build-hy4-70\strata-hy4.exe'); nat = '1'; b = 'build.hy4' }, @{ tag = 'hy4-legacy'; exe = (RepoPath 'build-hy4-70-legacy\strata-hy4.exe'); nat = '0'; b = 'build.hy4-legacy' })) {
    Add-Step @{ Id = "A.hy4.e2e-$($h.tag -replace '^hy4-', '')"; Run = 'A'; Area = 'hy4-inkling'; Phase = 'model'; Needs = (@($h.b) + $hy4Needs); Guide = 'hy4-inkling.md §4.1'
        MinFreeMiB = 28000; MinFreeRamGiB = 100; TimeoutMin = 60; Env = @{ HY4_SM70_NATIVE = $h.nat }; Pass = { param($t, $x) P-Info $t $x '(?i)^.*decode.*tok/s.*$' }
        Cmds = @(
            (New-PsCmd -Desc "mkdir `$R\$($h.tag)" -Data @{ d = (PathJoin $Rh $h.tag) } -Script { param($d) New-Item -ItemType Directory -Force $d.d | Out-Null; 'ok' }),
            (New-Cmd $h.exe @('--model', $HY4SQ, '--engram', $HY4ENG, '--tokens', $IDS, '--gen', '64', '--greedy', '--det', '1', '--save-logits', '--out', (PathJoin $Rh $h.tag)) (PathJoin $Rh "$($h.tag).log"))) }
}
Add-Step @{ Id = 'A.hy4.R32.fc'; Run = 'A'; Area = 'hy4-inkling'; Phase = 'model'; NeedIdle = $false; Needs = @('step:A.hy4.e2e-default', 'step:A.hy4.e2e-legacy'); Guide = 'hy4-inkling.md §4.1 "BM-R32 pass"'
    Pass = $passFc
    Cmds = @((New-Cmd 'fc.exe' @('/b', (PathJoin $Rh 'hy4-default\logits.npy'), (PathJoin $Rh 'hy4-legacy\logits.npy')) (PathJoin $Rh 'r32-fc.txt'))) }
Add-Manual 'A.hy4.V6.e2e-judge' 'A' 'hy4-inkling' 'model' 'hy4-inkling.md §4.1 "BM-V6 end to end"' 'hy4-native vs hy4-default: generated ids should match for most of the 64 tokens; read the decode tok/s lines'
Add-Manual 'A.hy4.R31.gguf' 'A' 'hy4-inkling' 'model' 'hy4-inkling.md §4.2' 'no concrete command: your usual hy4-gguf greedy run with STRATA_HY4_FLASH_MLA70_ROWB=0 and 1; save r31-gguf-rowb0.log / r31-gguf-rowb1.log'
$inkEnv = @{}
if ($null -ne (KV 'INKDF2')) { $inkEnv.STRATA_INK_DFLASH2 = (KV 'INKDF2') }
if ($null -ne (KV 'InkBenchCorpus')) { $inkEnv.STRATA_INK_BENCH_CORPUS = (KV 'InkBenchCorpus') }
function InkEnv([hashtable]$extra) { $h = @{}; foreach ($k in $inkEnv.Keys) { $h[$k] = $inkEnv[$k] }; foreach ($k in $extra.Keys) { $h[$k] = $extra[$k] }; return $h }
$passSpec = { param($t, $x) $e = Test-Exits $x; if ($e -ne '') { return "FAIL: $e" }; $l = First-Match $t '^.*speculative vs plain.*$'; if ($l -match 'identical') { return "PASS: $l" }; if ($l -ne '') { return "FAIL: $l" }; return 'FAIL: no "speculative vs plain" line' }
$inkNeeds = @('build.ink', 'file:INK', 'file:IdsTxt')
foreach ($v in '0', '1') {
    Add-Step @{ Id = "A.ink.I1.speccheck-f16-$v"; Run = 'A'; Area = 'hy4-inkling'; Phase = 'model'; Needs = $inkNeeds; Guide = 'hy4-inkling.md §4.3'
        MinFreeMiB = 28000; MinFreeRamGiB = 60; TimeoutMin = 60; Env = (InkEnv @{ STRATA_INK_DFLASH2_F16 = $v }); Pass = $passSpec
        Cmds = @((New-Cmd $INKEXE @('--spec-check', '64', '--native', $INK, '--prompt-ids', "@$IDS") (PathJoin $Rh "i1-speccheck-f16-$v.txt"))) }
}
foreach ($p in '1', '4') {
    foreach ($v in '0', '1') {
        Add-Step @{ Id = "A.ink.I1.bench-p$p-f16-$v"; Run = 'A'; Area = 'hy4-inkling'; Phase = 'model'; Needs = @('build.ink', 'file:INK'); Guide = 'hy4-inkling.md §4.3'
            MinFreeMiB = 28000; MinFreeRamGiB = 60; TimeoutMin = 60; Env = (InkEnv @{ STRATA_INK_DFLASH2_F16 = $v }); Pass = { param($t, $x) P-Info $t $x '(?i)^.*accept.*$' }
            Cmds = @((New-Cmd $INKEXE @('--bench', '--native', $INK, '--prompt-len', '512', '--gen', '256', '--parallel', $p) (PathJoin $Rh "i1-bench-p$p-f16-$v.txt"))) }
    }
}
Add-Manual 'A.ink.I1.acceptance' 'A' 'hy4-inkling' 'model' 'hy4-inkling.md §4.3 "Pass"' 'acceptance at F16=1 no more than ~2% below F16=0; decode tok/s at --parallel 1 and 4'
foreach ($v in '0', '1') {
    Add-Step @{ Id = "A.ink.R60.speccheck-wl$v"; Run = 'A'; Area = 'hy4-inkling'; Phase = 'model'; Needs = $inkNeeds; Guide = 'hy4-inkling.md §4.4'
        MinFreeMiB = 28000; MinFreeRamGiB = 60; TimeoutMin = 60; Env = (InkEnv @{ STRATA_INK_SK_WORD_LOADS = $v }); Pass = { param($t, $x) P-Info $t $x '^.*\[spec-check\] fingerprint.*$' }
        Cmds = @((New-Cmd $INKEXE @('--spec-check', '64', '--native', $INK, '--prompt-ids', "@$IDS") (PathJoin $Rh "r60-speccheck-wl$v.txt"))) }
    Add-Step @{ Id = "A.ink.R60.bench-wl$v"; Run = 'A'; Area = 'hy4-inkling'; Phase = 'model'; Needs = @('build.ink', 'file:INK'); Guide = 'hy4-inkling.md §4.4'
        MinFreeMiB = 28000; MinFreeRamGiB = 60; TimeoutMin = 60; Env = (InkEnv @{ STRATA_INK_SK_WORD_LOADS = $v }); Pass = { param($t, $x) P-Info $t $x '(?i)^.*decode.*tok/s.*$' }
        Cmds = @((New-Cmd $INKEXE @('--bench', '--native', $INK, '--prompt-len', '512', '--gen', '256') (PathJoin $Rh "r60-bench-wl$v.txt"))) }
}
Add-Step @{ Id = 'A.ink.R60.fingerprint'; Run = 'A'; Area = 'hy4-inkling'; Phase = 'model'; NeedIdle = $false; Needs = @('step:A.ink.R60.speccheck-wl0', 'step:A.ink.R60.speccheck-wl1'); Guide = 'hy4-inkling.md §4.4 "Pass" (fingerprint identical at 0 and 1)'
    Pass = { param($t, $x) P-Cmp $t $x }
    Cmds = @((New-PsCmd -Desc 'compare the [spec-check] fingerprint lines' -Out (PathJoin $Rh 'r60-fingerprint-compare.txt') -Data @{ a = (PathJoin $Rh 'r60-speccheck-wl0.txt'); b = (PathJoin $Rh 'r60-speccheck-wl1.txt') } -Script {
                param($d) $fa = (Select-String -Path $d.a -Pattern '\[spec-check\] fingerprint' | Select-Object -Last 1); $fb = (Select-String -Path $d.b -Pattern '\[spec-check\] fingerprint' | Select-Object -Last 1)
                if ($null -eq $fa -or $null -eq $fb) { return 'MISSING fingerprint line' }
                if ($fa.Line.Trim() -eq $fb.Line.Trim()) { "SAME $($fa.Line.Trim())" } else { "DIFFERENT wl0: $($fa.Line.Trim()) / wl1: $($fb.Line.Trim())" } })) }
Add-Manual 'A.hy4.sweeps' 'A' 'hy4-inkling' 'model' 'hy4-inkling.md §6' 'guide-only sweeps (HY4_HOST_KV_STAGE, --mla-blocks, HY4_DP4A, HY4_CUBLAS_PF, --decode-graphs, HY4_KV_Q8, ROWB): keep a default unless a value wins by > 3%'
Add-Manual 'A.hy4.download' 'A' 'hy4-inkling' 'model' 'hy4-inkling.md §1' 'Hy4 SQ-128 + Engram, Hy4.1-Flash Q4_K_M + pack dir, Inkling-2-Mini SQ + dflash2.safetensors, an ids.txt of ~512 ids; set the HY4*/INK*/IdsTxt keys'
# Run B: BM-H1
Add-Step @{ Id = 'B.hy4.H1.winsat'; Run = 'B'; Area = 'hy4-inkling'; Phase = 'bench'; Needs = @('key:WinsatDrive'); Guide = 'hy4-inkling.md §5 (winsat needs an elevated shell)'
    MinFreeRamGiB = 1; TimeoutMin = 20; Pass = { param($t, $x) P-Info $t $x '(?i)^.*Disk\s+Sequential.*$' }
    Cmds = @((New-Cmd 'winsat' @('disk', '-seq', '-read', '-drive', (KS 'WinsatDrive')) (PathJoin $RhB 'h1-winsat.txt'))) }
$h1Needs = @('build.hy4', 'file:HY4GG', 'file:HY4PACK', 'key:Hy4GgufBenchArgs')
$h1Base = @('--native', $HY4GG, '--pack', $HY4PACK, '--context', '32768')
$benchArgs = @(); $ba = KV 'Hy4GgufBenchArgs'; if ($null -ne $ba) { $benchArgs = @($ba) } else { $benchArgs = @('<Hy4GgufBenchArgs>') }
$passH1 = { param($t, $x) P-Info $t $x '^.*HY4_FLASH_SSD_PROBE.*$' }
foreach ($g in '4.5', 'auto') {
    Add-Step @{ Id = "B.hy4.H1.ssd24-gbps-$g"; Run = 'B'; Area = 'hy4-inkling'; Phase = 'model'; Needs = $h1Needs; Guide = 'hy4-inkling.md §5'
        MinFreeMiB = 28000; MinFreeRamGiB = 40; TimeoutMin = 60; Pass = $passH1
        Env = @{ STRATA_HY4_FLASH_SSD_STORE = '1'; STRATA_HY4_FLASH_SSD_RAM_GIB = '24'; STRATA_HY4_FLASH_SSD_GBPS = $g }
        Cmds = @((New-Cmd (RepoPath 'build-hy4-70\strata-hy4-gguf.exe') ($h1Base + $benchArgs) (PathJoin $RhB "h1-ssd24-gbps-$g.log"))) }
}
Add-Step @{ Id = 'B.hy4.H1.ssd8-auto'; Run = 'B'; Area = 'hy4-inkling'; Phase = 'model'; Needs = $h1Needs; Guide = 'hy4-inkling.md §5'
    MinFreeMiB = 28000; MinFreeRamGiB = 24; TimeoutMin = 60; Pass = $passH1
    Env = @{ STRATA_HY4_FLASH_SSD_STORE = '1'; STRATA_HY4_FLASH_SSD_RAM_GIB = '8'; STRATA_HY4_FLASH_SSD_GBPS = 'auto' }
    Cmds = @((New-Cmd (RepoPath 'build-hy4-70\strata-hy4-gguf.exe') ($h1Base + $benchArgs) (PathJoin $RhB 'h1-ssd8-auto.log'))) }
foreach ($n in '4', '8', '16') {
    Add-Step @{ Id = "B.hy4.H1.threads-$n"; Run = 'B'; Area = 'hy4-inkling'; Phase = 'model'; Needs = $h1Needs; Guide = 'hy4-inkling.md §5 (optional sweep, same setup, auto)'
        MinFreeMiB = 28000; MinFreeRamGiB = 40; TimeoutMin = 60; Pass = $passH1
        Env = @{ STRATA_HY4_FLASH_SSD_STORE = '1'; STRATA_HY4_FLASH_SSD_RAM_GIB = '24'; STRATA_HY4_FLASH_SSD_GBPS = 'auto'; STRATA_HY4_FLASH_SSD_THREADS = $n }
        Cmds = @((New-Cmd (RepoPath 'build-hy4-70\strata-hy4-gguf.exe') ($h1Base + $benchArgs) (PathJoin $RhB "h1-threads-$n.log"))) }
}

# ============ Run D: batch 2 (batch2-core.md, batch2-ling32.md, batch2-dsv41-ncx.md, EXTERNAL_COMPARISON.md "Start here") ============
# Each guide's "Runner steps" table, one step per row, output under runD\<area>\. Steps that an A/B/C step already runs with the same
# command and env are not repeated: those steps list 'D' in Runs (their output stays in their own run folder; see each Note):
#   A.l32.V3.ctest-v3chain (= l32.BM2-5l.ctest-v3), A.l32.R47.nr1/2/4 + gen-cmp (item 10: STRATA_L32_S8P1_NR),
#   B.dsperf.base / lfu / split2 / split4 / thr16 + ids-cmp (item 10: DS4_STORE_POLICY, DS4_READ_SPLIT, DS4_STORE_THREADS 8 = default / 16).
function P-HasAll([string]$t, $x, [string[]]$res) {
    $e = Test-Exits $x; if ($e -ne '') { return "FAIL: $e" }
    foreach ($re in $res) { if ($t -notmatch $re) { return "FAIL: no line matching '$re'" } }
    return "PASS: every expected line ($($res.Count)) found"
}
$RcD = AD 'D' 'core'; $RlD = AD 'D' 'ling32-batch2'; $RnD = AD 'D' 'nemochonk'; $RpD = AD 'D' 'ds-perf'; $RsD = AD 'D' 'sweeps'

# ---- batch2-core.md ----
$passI8h = { param($t, $x)
    if ($x.Count -gt 0 -and $x[-1] -eq 77) { return 'INFO: exit 77: tile 5 was not taken (not a V100, or STRATA_I8_SM70=0): skipped' }
    $e = Test-Exits $x; if ($e -ne '') { return "FAIL: $e" }
    $f = First-Match $t '^.*\bFAIL\b.*$'; if ($f -ne '') { return "FAIL: $f" }
    $bad = @(($t -split "`r?`n") | Where-Object { $_ -match '^\s*i8h ' -and $_ -notmatch 'tile 5 vs tile 2 same' }); if ($bad.Count -gt 0) { return "FAIL: $($bad[0].Trim())" }
    $m = [regex]::Match($t, 'native_i8_parity --i8h: all ok \((\d+) format/shape rows')
    if (-not $m.Success) { return 'FAIL: no "native_i8_parity --i8h: all ok (N format/shape rows" line' }
    if ([int]$m.Groups[1].Value -le 0) { return "FAIL: $($m.Value) (N must be > 0)" }
    return "PASS: $(First-Match $t '^native_i8_parity --i8h: all ok.*$')" }
Add-Step @{ Id = 'D.core.BM2-1.i8h'; Run = 'D'; Area = 'core'; Phase = 'correct'; Needs = @('build.core-flash'); Guide = 'batch2-core.md BM2-1 (I8H_LDH 136 -> 140, default on)'
    MinFreeMiB = 1024; MinFreeRamGiB = 2; Pass = $passI8h
    Cmds = @((New-Cmd (RepoPath 'build-bm-flash\native_i8_parity.exe') @('--i8h') (PathJoin $RcD 'BM2-1-i8h.txt'))) }
$passI8hBench = { param($t, $x)
    $e = Test-Exits $x; if ($e -ne '') { return "FAIL: $e" }
    if ($t -notmatch '(?m)^RESULT ') { return 'FAIL: no RESULT line' }
    $tables = [regex]::Split($t, '(?m)^\s+path\s+ms median.*$'); $n = 0
    for ($i = 1; $i -lt $tables.Count; $i++) {
        $h3 = [regex]::Match($tables[$i], '(?m)^\s+I8t3\s.*?\b([0-9a-f]{16})\s+-?\d+\s*$'); $h5 = [regex]::Match($tables[$i], '(?m)^\s+I8t5\s.*?\b([0-9a-f]{16})\s+-?\d+\s*$')
        if ($h3.Success -and $h5.Success) { $n++; if ($h3.Groups[1].Value -ne $h5.Groups[1].Value) { return "FAIL: table $i I8t3 hash $($h3.Groups[1].Value) <> I8t5 hash $($h5.Groups[1].Value)" } }
    }
    if ($n -eq 0) { return 'FAIL: no table with both an I8t3 and an I8t5 row' }
    return "PASS: I8t5 hash = I8t3 hash in $n tables (read the ms columns: I8t5 vs I8t3 at 8192 tokens)" }
Add-Step @{ Id = 'D.core.BM2-1.bench'; Run = 'D'; Area = 'core'; Phase = 'bench'; Needs = @('build.core-flash'); Guide = 'batch2-core.md BM2-1 "Bench"'
    MinFreeMiB = 6144; MinFreeRamGiB = 8; Pass = $passI8hBench
    Cmds = @((New-Cmd (RepoPath 'build-bm-flash\prefill_expert_paths_bench.exe') @('--shape=flash', '--tokens=8192,20000', '--only=IQ3_S / IQ4_NL', '--only=IQ3_XXS / IQ4_NL', '--only=IQ2_S / Q2_0', '--i8-tm=3,5', '--no-mmq', '--no-fp16', '--no-fused', '--no-grp', '--no-ref') (PathJoin $RcD 'BM2-1-bench.txt'))) }
$passB6 = { param($t, $x)
    $e = Test-Exits $x; if ($e -ne '') { return "FAIL: $e" }
    if ($t -cmatch 'NOT TAKEN') { return "FAIL: $(First-Match $t '^.*NOT TAKEN.*$')" }
    $d = First-Match $t '^.*\b(DIFF|NONFINITE)\b.*$'; if ($d -ne '') { return "FAIL: $d" }
    if ($t -cmatch 'b6_mmvq_bench: ok') { return 'PASS: b6_mmvq_bench: ok (flip rule: B ms < A ms at cols 1 for the K-quant rows)' }
    return 'FAIL: no "b6_mmvq_bench: ok" line' }
Add-Step @{ Id = 'D.core.BM2-4.b6'; Run = 'D'; Area = 'core'; Phase = 'bench'; Needs = @('build.core-flash'); Guide = 'batch2-core.md BM2-4'
    MinFreeMiB = 2048; MinFreeRamGiB = 2; Pass = $passB6
    Cmds = @((New-Cmd (RepoPath 'build-bm-flash\b6_mmvq_bench.exe') @('500', '0', 'nw2') (PathJoin $RcD 'BM2-4-b6-nw2.txt'))) }
Add-Step @{ Id = 'D.core.BM2-4.multi'; Run = 'D'; Area = 'core'; Phase = 'correct'; Needs = @('build.core-flash'); Guide = 'batch2-core.md BM2-4'
    MinFreeMiB = 1024; MinFreeRamGiB = 2; Env = @{ STRATA_SM70_MMVQ_NW_EXACT = '1' }; Pass = { param($t, $x) P-Has $t $x 'mmvq_multi_parity: ok\.' 'mmvq_multi_parity: ok.' }
    Cmds = @((New-Cmd (RepoPath 'build-bm-flash\mmvq_multi_parity.exe') @() (PathJoin $RcD 'BM2-4-multi-parity.txt'))) }
Add-Manual 'D.core.BM2-4.decode' 'D' 'core' 'model' 'batch2-core.md BM2-4 "Decode"' 'serve setup: Flash-Next IQ2_XS or IQ3_XXS greedy, with and without STRATA_SM70_MMVQ_NW_EXACT=1; decode tok/s median of 6 x 512 tokens, identical greedy text; save BM2-4-decode-<arm>.log'
$passQ4sPar = { param($t, $x)
    $r = P-Default $t $x; if ($r -ne 'PASS') { return $r }
    if ($t -notmatch 'PASS \[5\] .*vs decode8_int_h 0 of .*nibble vs default 0 of .*eff 0 of') { return 'FAIL: no "PASS [5] ... decode8_int_h 0 of ... nibble vs default 0 of ... eff 0 of" line' }
    if ($t -notmatch 'PASS \[4b') { return 'FAIL: no "PASS [4b" line' }
    return 'PASS: [5] three times 0 differ (incl. the b0fe964c5 zero-point fix: "(q - 7.5) * eff 0 of"), [4b] PASS' }
Add-Step @{ Id = 'D.core.BM2-5c.off'; Run = 'D'; Area = 'core'; Phase = 'correct'; Needs = @('build.core-q4'); Guide = 'batch2-core.md BM2-5c fix + BM2-5c (LOP3 off)'
    MinFreeMiB = 1024; MinFreeRamGiB = 4; Env = @{ STRATA_Q4S_LOP3 = $null }; Pass = $passQ4sPar
    Note = 'this run is also the BM2-5c fix test (the guide saves it twice: BM2-5c-q4s-parity.txt and BM2-5c-lop3-off.txt are the same command); the q4s zero-point fix b0fe964c5 changes q4_lite prompt output on Volta/Turing'
    Cmds = @((New-Cmd (RepoPath 'build-bm-q4\q4s_parity.exe') @() (PathJoin $RcD 'BM2-5c-lop3-off.txt'))) }
Add-Step @{ Id = 'D.core.BM2-5c.on'; Run = 'D'; Area = 'core'; Phase = 'correct'; Needs = @('build.core-q4'); Guide = 'batch2-core.md BM2-5c (STRATA_Q4S_LOP3=1)'
    MinFreeMiB = 1024; MinFreeRamGiB = 4; Env = @{ STRATA_Q4S_LOP3 = '1' }; Pass = $passQ4sPar
    Cmds = @((New-Cmd (RepoPath 'build-bm-q4\q4s_parity.exe') @() (PathJoin $RcD 'BM2-5c-lop3-on.txt'))) }
Add-Step @{ Id = 'D.core.BM2-5c.cmp'; Run = 'D'; Area = 'core'; Phase = 'correct'; Needs = @('step:D.core.BM2-5c.off', 'step:D.core.BM2-5c.on'); Guide = 'batch2-core.md BM2-5c "Pass" ([4b] max_rel_l2 / max_abs equal in both files)'
    Pass = { param($t, $x) P-Cmp $t $x }
    Cmds = @((New-PsCmd -Desc 'compare the [4b] max_rel_l2 / max_abs values (off vs on)' -Out (PathJoin $RcD 'BM2-5c-4b-compare.txt') -Data @{ a = (PathJoin $RcD 'BM2-5c-lop3-off.txt'); b = (PathJoin $RcD 'BM2-5c-lop3-on.txt') } -Script {
                param($d)
                $re = 'PASS \[4b[^\]]*\].*?max_rel_l2=(\S+)\s+max_abs=(\S+)'
                $va = @(Select-String -Path $d.a -Pattern $re | ForEach-Object { "$($_.Matches[0].Groups[1].Value)/$($_.Matches[0].Groups[2].Value)" })
                $vb = @(Select-String -Path $d.b -Pattern $re | ForEach-Object { "$($_.Matches[0].Groups[1].Value)/$($_.Matches[0].Groups[2].Value)" })
                if ($va.Count -eq 0) { return 'MISSING [4b] lines in BM2-5c-lop3-off.txt' }
                if (($va -join ',') -eq ($vb -join ',')) { "SAME [4b] max_rel_l2/max_abs: $($va -join ', ')" } else { "DIFFERENT [4b] max_rel_l2/max_abs: off $($va -join ', ') / on $($vb -join ', ')" } })) }
Add-Manual 'D.core.BM2-5c.prompt' 'D' 'core' 'model' 'batch2-core.md BM2-5c fix "End-to-end" + BM2-5c "Bench"' 'serve setup: q4_lite 8K prompt, arms base / STRATA_Q4S_LOP3=1 / STRATA_HMMA_GROUPED=0 / both; prompt tok/s (--stats), greedy text identical within each pair; 32K needles 3/3 on base (the b0fe964c5 fix changes the prompt output vs the previous build); save BM2-5c-prompt-<arm>.log'
$passFes = { param($t, $x)
    $e = Test-Exits $x; if ($e -ne '') { return "FAIL: $e" }
    if ($t -notmatch 'file_expert_source_test: PASS') { return 'FAIL: no "file_expert_source_test: PASS" line' }
    $m = [regex]::Match($t, 'stage-direct reads (\d+)')
    if (-not $m.Success) { return "FAIL: no 'stage-direct reads N' line $(First-Match $t '^.*stage-direct reads.*$')" }
    if ([int]$m.Groups[1].Value -lt 14) { return "FAIL: $($m.Value) (need >= 14)" }
    return "PASS: file_expert_source_test: PASS, $($m.Value)" }
Add-Step @{ Id = 'D.core.BM2-8.host'; Run = 'D'; Area = 'core'; Phase = 'correct'; Needs = @('build.core-flash'); Guide = 'batch2-core.md "BM2-8 tests" 1 (host test)'
    MinFreeMiB = 0; MinFreeRamGiB = 2; Pass = $passFes
    Cmds = @((New-Cmd (RepoPath 'build-bm-flash\file_expert_source_test.exe') @() (PathJoin $RcD 'BM2-8-fes-test.txt'))) }
Add-Manual 'D.core.BM2-8.gate' 'D' 'core' 'model' 'batch2-core.md "BM2-8 tests" 2 (model gate)' 'serve setup: Flash-Next IQ3_S (or IQ3_XXS), --ssd-experts or --resident-budget-gib 16, 4096-token prompt + 512 greedy; arms base / STRATA_STAGE_PIN=1 / STRATA_STAGE_DIRECT=1 / both; answers SHA-256 equal to base; save BM2-8-<arm>.log'
Add-Manual 'D.core.BM2-9.mapped' 'D' 'core' 'model' 'batch2-core.md BM2-9' 'serve setup (core.md BM-S5a test 2, mapped tier): STRATA_IO_PREFETCH=1 with nothing / STRATA_IO_PF_RANDOM=0 / STRATA_IO_PF_PVM=1, each cold (reboot or RAMMap -Et) and warm; identical text, decode tok/s, pf_used / pf_unused, standby size; save BM2-9-<arm>-<cold|warm>.log'

# ---- batch2-ling32.md (area ling32-batch2) ----
Add-Step @{ Id = 'D.l32.BM2.test'; Run = 'D'; Area = 'ling32-batch2'; Phase = 'correct'; Needs = @('build.l32'); Guide = 'batch2-ling32.md BM2-5l / BM2-7l (ling32_bm2_test)'
    MinFreeMiB = 1024; MinFreeRamGiB = 4; Pass = { param($t, $x) P-Has $t $x 'ling32_bm2_test: all passed' 'ling32_bm2_test: all passed' }
    Cmds = @((New-Cmd (RepoPath 'build-bm-l32\ling32_bm2_test.exe') @() (PathJoin $RlD 'bm2-test.txt'))) }
Add-Step @{ Id = 'D.l32.BM2.v3-test'; Run = 'D'; Area = 'ling32-batch2'; Phase = 'correct'; Needs = @('build.l32'); Guide = 'batch2-ling32.md BM2-5l / BM2-6l (ling32_v3_test: LOP3 inside V3, the probe gate)'
    MinFreeMiB = 2048; MinFreeRamGiB = 4; Pass = { param($t, $x) P-Has $t $x 'BM2-6l WMMA fragment-map probe: ok[\s\S]*ling32_v3_test: all passed' 'BM2-6l probe: ok ... ling32_v3_test: all passed' }
    Cmds = @((New-Cmd (RepoPath 'build-bm-l32\ling32_v3_test.exe') @() (PathJoin $RlD 'bm2-v3-test.txt'))) }
Add-Step @{ Id = 'D.l32.BM2-7l.ctest-pack'; Run = 'D'; Area = 'ling32-batch2'; Phase = 'correct'; Needs = @('build.l32'); Guide = 'batch2-ling32.md BM2-7l'
    MinFreeMiB = 2048; MinFreeRamGiB = 4; Env = @{ STRATA_L32_ROWDOT_PACK = '1' }; Pass = $passCtest
    Cmds = @((New-Cmd 'ctest' @('--test-dir', 'build-bm-l32', '-R', 'ling32_kernel_test|ling32_model_test|ling32_forward_test|ling32_mtp_tier_regress', '--output-on-failure') (PathJoin $RlD 'bm2-7l-ctest-pack.txt'))) }
Add-Step @{ Id = 'D.l32.BM2-7l.bench'; Run = 'D'; Area = 'ling32-batch2'; Phase = 'bench'; Needs = @('build.l32'); Guide = 'batch2-ling32.md BM2-7l'
    MinFreeMiB = 4096; MinFreeRamGiB = 4
    Pass = { param($t, $x) if ($t -cmatch 'DIFFERENT') { return "FAIL: $(First-Match $t '^.*DIFFERENT.*$')" }; P-Has $t $x ': 0 of \d+\s+bit-identical' ': 0 of N bit-identical' }
    Cmds = @((New-Cmd (RepoPath 'build-bm-l32\ling32_bench.exe') @('rowdotpack') (PathJoin $RlD 'bm2-7l-bench.txt'))) }
foreach ($l in '1', '0') {
    $re = 'generated \d+ tokens'; $what = 'generated N tokens'
    if ($l -eq '1') { $re = 'probe ok[\s\S]*generated \d+ tokens'; $what = 'probe ok ... generated N tokens' }
    Add-Step @{ Id = "D.l32.BM2-5l.e2e-lop3-$l"; Run = 'D'; Area = 'ling32-batch2'; Phase = 'model'; Needs = $l32Needs; Guide = 'batch2-ling32.md BM2-5l (model)'
        MinFreeMiB = 30000; MinFreeRamGiB = 100; TimeoutMin = 60; Env = @{ STRATA_L32_V3 = '2'; STRATA_L32_S4_LOP3 = $l }; PassRe = $re; PassWhat = $what
        Pass = { param($t, $x, $s) P-Has $t $x $s.PassRe $s.PassWhat }
        Cmds = @((New-Cmd $L32EXE @('--model', $L32, '--tokens', $tok4k, '--gen', '64', '--temp', '0', '--profile') (PathJoin $RlD "bm2-5l-e2e-4k-lop3$l.txt"))) }
}
Add-Step @{ Id = 'D.l32.BM2-5l.gen-cmp'; Run = 'D'; Area = 'ling32-batch2'; Phase = 'model'; NeedIdle = $false; Needs = @('step:D.l32.BM2-5l.e2e-lop3-1', 'step:D.l32.BM2-5l.e2e-lop3-0'); Guide = 'batch2-ling32.md "Runner steps" compare (GEN: lop3 1 = lop3 0)'
    Pass = { param($t, $x) P-Cmp $t $x }
    Cmds = @((New-PsCmd -Desc 'GEN: ids lop3 0 vs lop3 1' -Script $genCmp -Out (PathJoin $RlD 'bm2-5l-gen-compare.txt') -Data @{ pairs = @(, @((PathJoin $RlD 'bm2-5l-e2e-4k-lop31.txt'), (PathJoin $RlD 'bm2-5l-e2e-4k-lop30.txt'))) })) }
foreach ($p in '0', '1') {
    $re = 'generated \d+ tokens'; $what = 'generated N tokens'
    if ($p -eq '1') { $re = 'BM2-7l: \d+ S4/S5/S6[\s\S]*generated \d+ tokens'; $what = 'BM2-7l: N S4/S5/S6 ... generated N tokens' }
    Add-Step @{ Id = "D.l32.BM2-7l.decode-pack$p"; Run = 'D'; Area = 'ling32-batch2'; Phase = 'model'; Needs = $l32Needs; Guide = 'batch2-ling32.md BM2-7l (model)'
        MinFreeMiB = 30000; MinFreeRamGiB = 100; TimeoutMin = 60; Env = @{ STRATA_L32_ROWDOT_PACK = $p }; PassRe = $re; PassWhat = $what
        Pass = { param($t, $x, $s) P-Has $t $x $s.PassRe $s.PassWhat }
        Cmds = @((New-Cmd $L32EXE @('--model', $L32, '--tokens', $tok4k, '--gen', '256', '--temp', '0') (PathJoin $RlD "bm2-7l-decode-pack$p.txt"))) }
}
Add-Step @{ Id = 'D.l32.BM2-7l.gen-cmp'; Run = 'D'; Area = 'ling32-batch2'; Phase = 'model'; NeedIdle = $false; Needs = @('step:D.l32.BM2-7l.decode-pack0', 'step:D.l32.BM2-7l.decode-pack1'); Guide = 'batch2-ling32.md "Runner steps" compare (GEN: pack0 = pack1; flip at >= 1 % decode)'
    Pass = { param($t, $x) P-Cmp $t $x }
    Cmds = @((New-PsCmd -Desc 'GEN: ids pack1 vs pack0' -Script $genCmp -Out (PathJoin $RlD 'bm2-7l-gen-compare.txt') -Data @{ pairs = @(, @((PathJoin $RlD 'bm2-7l-decode-pack0.txt'), (PathJoin $RlD 'bm2-7l-decode-pack1.txt'))) })) }

# ---- batch2-dsv41-ncx.md: BM2-2 (ncx, area nemochonk) ----
$passExit0 = { param($t, $x) $e = Test-Exits $x; if ($e -ne '') { return "FAIL: $e" }; return 'PASS: exit 0' }
foreach ($g in @(@{ n = 'old'; e = @{ NCX_OLDTC2 = '0'; NCX_OLDTC_SKIP16 = '0' } }, @{ n = 'new'; e = @{ NCX_OLDTC2 = '0'; NCX_OLDTC_SKIP16 = $null } })) {
    Add-Step @{ Id = "D.nc.BM2-2.$($g.n)-golden"; Run = 'D'; Area = 'nemochonk'; Phase = 'model'; Needs = $ncNeeds; Guide = 'batch2-dsv41-ncx.md BM2-2 (v1 kernels forced: NCX_OLDTC2=0)'
        MinFreeMiB = 24000; MinFreeRamGiB = 60; TimeoutMin = 120; Env = $g.e; Pass = $passExit0
        Cmds = @((New-Cmd $NCX @('golden', '--model', $U, '--prompts', $AbPrompts, '--out', (PathJoin $RnD "bm2_2_$($g.n)"), '--ctx', '8192', '--tmax', '1024') (PathJoin $RnD "bm2_2_$($g.n).stdout.txt") (PathJoin $RnD "bm2_2_$($g.n).log"))) }
    $eb = @{ NCX_PROF = '1' }; foreach ($k in $g.e.Keys) { $eb[$k] = $g.e[$k] }
    Add-Step @{ Id = "D.nc.BM2-2.bench-$($g.n)"; Run = 'D'; Area = 'nemochonk'; Phase = 'bench'; Needs = $ncNeeds; Guide = 'batch2-dsv41-ncx.md BM2-2 (x_w1 / x_w2 of NCX_PROF in the log: new not slower)'
        MinFreeMiB = 24000; MinFreeRamGiB = 60; TimeoutMin = 60; Env = $eb; Out = (PathJoin $RnD "bm2_2_$($g.n)_bench.json")
        Pass = { param($t, $x) P-Has $t $x '"prefill_tok_s"' '"prefill_tok_s"' }
        Cmds = @((New-Cmd $NCX @('bench', '--model', $U, '--prompts', $AbPrompts, '--ids', '4096', '--gen', '16', '--ctx', '8192') (PathJoin $RnD "bm2_2_$($g.n)_bench.json") (PathJoin $RnD "bm2_2_$($g.n)_bench.log"))) }
}
NcCmp 'D.nc.BM2-2.cmp' 'D' $RnD 'bm2_2_old' 'bm2_2_new' 'bm2_2.cmp.json' 'identity' @('step:D.nc.BM2-2.old-golden', 'step:D.nc.BM2-2.new-golden') 'batch2-dsv41-ncx.md BM2-2 "Pass" (byte-identical; the guide lists it as correct, it runs after the goldens)'

# ---- batch2-dsv41-ncx.md: BM2-3 / BM2-6d / BM2-7d (dsv41, area ds-perf) ----
$dsAllOk = 'ALL ds4_q10_cuda_test sm_70 CHECKS PASSED'
Add-Step @{ Id = 'D.ds.BM2-3.attn70'; Run = 'D'; Area = 'ds-perf'; Phase = 'correct'; Needs = @('build.dsv41-bm'); Guide = 'batch2-dsv41-ncx.md BM2-3 (kA7Ld 528, swizzled score store)'
    MinFreeMiB = 4000; MinFreeRamGiB = 4; ClearEnv = @('DS4_')
    Note = 'max err / mean should equal runC\ds-perf\runC-attn70.txt digit for digit (same test source): read by hand'
    Pass = { param($t, $x) if ($t -cmatch '\[FAIL\]') { return "FAIL: $(First-Match $t '^.*\[FAIL\].*$')" }; P-HasAll $t $x @('\[PASS\] BM2-6d WMMA fragment probe \(sparse_attn_wmma70\)', '\[PASS\] BM-V4a sparse_attn_wmma70', $dsAllOk) }
    Cmds = @((New-Cmd (RepoPath 'build\dsv41-bm\ds4_q10_cuda_test.exe') @('--attn70', '--bench') (PathJoin $RpD 'runC-bm2-attn70.txt'))) }
Add-Step @{ Id = 'D.ds.BM2-6d.moe884'; Run = 'D'; Area = 'ds-perf'; Phase = 'correct'; Needs = @('build.dsv41-bm'); Guide = 'batch2-dsv41-ncx.md BM2-6d (probe gate)'
    MinFreeMiB = 4000; MinFreeRamGiB = 4; ClearEnv = @('DS4_')
    Pass = { param($t, $x) if ($t -cmatch '\[FAIL\]') { return "FAIL: $(First-Match $t '^.*\[FAIL\].*$')" }; P-HasAll $t $x @('\[PASS\] BM2-6d WMMA fragment probe \(mx_set_tc70\)', '\[PASS\] BM-V4b', $dsAllOk) }
    Cmds = @((New-Cmd (RepoPath 'build\dsv41-bm\ds4_q10_cuda_test.exe') @('--moe884', '--bench') (PathJoin $RpD 'runC-bm2-moe884.txt'))) }
Add-Step @{ Id = 'D.ds.BM2-6d.probe-fail'; Run = 'D'; Area = 'ds-perf'; Phase = 'correct'; Needs = @('build.dsv41-bm'); Guide = 'batch2-dsv41-ncx.md BM2-6d (forced probe failure: the fallback)'
    MinFreeMiB = 2000; MinFreeRamGiB = 4; ClearEnv = @('DS4_'); Env = @{ DS4_WMMA70_PROBE_FAIL = '1' }
    Pass = { param($t, $x) P-HasAll $t $x @('\[PASS\] BM2-6d mx_set_tc70 fallback', '\[PASS\] BM2-6d sparse_attn_wmma70 fallback', $dsAllOk) }
    Cmds = @((New-Cmd (RepoPath 'build\dsv41-bm\ds4_q10_cuda_test.exe') @('--moe884', '--attn70') (PathJoin $RpD 'runC-bm2-probe-fail.txt'))) }
Add-Step @{ Id = 'D.ds.BM2-7d.q8pack'; Run = 'D'; Area = 'ds-perf'; Phase = 'correct'; Needs = @('build.dsv41-bm'); Guide = 'batch2-dsv41-ncx.md BM2-7d (DS4_Q8_PACK36, off)'
    MinFreeMiB = 2000; MinFreeRamGiB = 4; ClearEnv = @('DS4_')
    Pass = { param($t, $x) P-HasAll $t $x @('\[PASS\] BM2-7d Q8_0 in 36-byte blocks') }
    Cmds = @((New-Cmd (RepoPath 'build\dsv41-bm\ds4_q10_cuda_test.exe') @('--q8pack') (PathJoin $RpD 'runA-bm2-q8pack.txt'))) }
Add-Step @{ Id = 'D.ds.BM2-7d.q8pack-bench'; Run = 'D'; Area = 'ds-perf'; Phase = 'bench'; Needs = @('build.dsv41-bm'); Guide = 'batch2-dsv41-ncx.md BM2-7d (flip: NC 1 >= 3 % faster on the large shapes)'
    MinFreeMiB = 2000; MinFreeRamGiB = 4; ClearEnv = @('DS4_')
    Pass = { param($t, $x) P-HasAll $t $x @('\[BENCH BM2-7d\] Q8_0 mv NC 1, 7168 x 2048') }
    Cmds = @((New-Cmd (RepoPath 'build\dsv41-bm\ds4_q10_cuda_test.exe') @('--q8pack', '--bench') (PathJoin $RpD 'runA-bm2-q8pack-bench.txt'))) }
foreach ($arm in 'base', 'q8p') {
    $envQ = @{ DS4_NO_EOS = '1' }; if ($arm -eq 'q8p') { $envQ.DS4_Q8_PACK36 = '1' }
    Add-Step @{ Id = "D.ds.BM2-7d.model-$arm"; Run = 'D'; Area = 'ds-perf'; Phase = 'model'; Needs = $dsPerfNeeds; Guide = 'batch2-dsv41-ncx.md BM2-7d (model A/B; check the log for the dense format)'
        MinFreeMiB = 30000; MinFreeRamGiB = 120; TimeoutMin = 90; ClearEnv = @('DS4_'); Env = $envQ; Pass = { param($t, $x) P-Has $t $x 'decode: .* tok/s' 'decode: ... tok/s' }
        Cmds = @((New-Cmd $EXEp @('--model', $Mp, '--engram', $Ep, '--ids', "@$ids4k", '--n', '128', '--max-context', '40960', '-v') (PathJoin $RpD "runA-bm2-q8p-$arm.ids") (PathJoin $RpD "runA-bm2-q8p-$arm.log"))) }
}
Add-Step @{ Id = 'D.ds.BM2-7d.ids-cmp'; Run = 'D'; Area = 'ds-perf'; Phase = 'model'; NeedIdle = $false; Needs = @('step:D.ds.BM2-7d.model-base', 'step:D.ds.BM2-7d.model-q8p'); Guide = 'batch2-dsv41-ncx.md BM2-7d "Pass / flip" (fc.exe /b: ids identical)'
    Pass = { param($t, $x) P-Cmp $t $x }
    Cmds = @((New-PsCmd -Desc 'byte-compare runA-bm2-q8p-q8p.ids with runA-bm2-q8p-base.ids (fc.exe /b equivalent)' -Out (PathJoin $RpD 'runA-bm2-q8p-ids-compare.txt') -Data @{ a = (PathJoin $RpD 'runA-bm2-q8p-base.ids'); b = (PathJoin $RpD 'runA-bm2-q8p-q8p.ids') } -Script {
                param($d) Compare-Bytes $d.a $d.b })) }

# ---- EXTERNAL_COMPARISON.md "Start here" item 10: env-only sweeps (area sweeps) ----
# DS4_STORE_POLICY / DS4_READ_SPLIT / DS4_STORE_THREADS and STRATA_L32_S8P1_NR: the Run B ds-perf and Run A R47 steps (Runs include D).
# ling32 pf_lead: STRATA_L32_PF_LEAD (ling32_tier_store.cu, default 2; read by the tier store only), same decode as R47.
foreach ($pl in '2', '3') {
    Add-Step @{ Id = "D.sweeps.l32.pf-lead$pl"; Run = 'D'; Area = 'sweeps'; Phase = 'model'; Needs = $l32Needs; Guide = 'EXTERNAL_COMPARISON.md "Start here" item 10 (ling32 pf_lead)'
        MinFreeMiB = 28000; MinFreeRamGiB = 100; TimeoutMin = 60; Env = @{ STRATA_L32_PF_LEAD = $pl }; Pass = $passGen
        Note = 'STRATA_L32_PF_LEAD: 2 is the default; the knob only acts when the tier store runs (check the log for "tier store")'
        Cmds = @((New-Cmd $L32EXE @('--model', $L32, '--tokens', $tok4k, '--gen', '256', '--temp', '0') (PathJoin $RsD "l32-pf-lead$pl.txt"))) }
}
Add-Step @{ Id = 'D.sweeps.l32.pf-lead-cmp'; Run = 'D'; Area = 'sweeps'; Phase = 'model'; NeedIdle = $false; Needs = @('step:D.sweeps.l32.pf-lead2', 'step:D.sweeps.l32.pf-lead3'); Guide = 'EXTERNAL_COMPARISON.md item 10 (a prefetch-timing knob: GEN ids must not change; compare decode tok/s)'
    Pass = { param($t, $x) P-Cmp $t $x }
    Cmds = @((New-PsCmd -Desc 'GEN: ids pf_lead 3 vs 2' -Script $genCmp -Out (PathJoin $RsD 'l32-pf-lead-gen-compare.txt') -Data @{ pairs = @(, @((PathJoin $RsD 'l32-pf-lead2.txt'), (PathJoin $RsD 'l32-pf-lead3.txt'))) })) }

# ------------------------------------------------------------------------------------------------------------------
# Selection
# ------------------------------------------------------------------------------------------------------------------
function Test-Wild([string]$id, [string[]]$pats) { foreach ($p in $pats) { if ($id -like $p) { return $true } } return $false }
$Sel = @()
foreach ($s in ($script:Steps | Sort-Object @{ e = { $PhaseOrder[$_.Phase] } }, @{ e = { $_.Index } })) {
    $inRun = $false; foreach ($r in $s.Runs) { if ($Run -contains $r) { $inRun = $true } }
    if (-not $inRun) { continue }
    if ($Phase -notcontains $s.Phase) { continue }
    if ($Only.Count -gt 0 -and -not (Test-Wild $s.Id $Only)) { continue }
    if ($Skip.Count -gt 0 -and (Test-Wild $s.Id $Skip)) { continue }
    $Sel += $s
}
$SelIds = @{}; foreach ($s in $Sel) { $SelIds[$s.Id] = $true }

# ------------------------------------------------------------------------------------------------------------------
# Runtime helpers
# ------------------------------------------------------------------------------------------------------------------
$Results = [ordered]@{}
$script:BuildChanged = @{}
$script:GpuFreed = $null
$script:GpuReason = ''
$script:ClocksLocked = $false
$script:EndReason = 'completed'
$script:CurStepStart = Get-Date

function Log([string]$msg) {
    $line = '{0} {1}' -f (Get-Date).ToString('yyyy-MM-dd HH:mm:ss'), $msg
    Write-Host $line
    if (-not $DryRun) { try { Add-Content -Path $RunnerLog -Value $line -Encoding UTF8 } catch { } }
}
function Quote-Arg([string]$a) {
    if ($a -eq '') { return '""' }
    if ($a -notmatch '[\s"]') { return $a }
    $sb = New-Object System.Text.StringBuilder
    [void]$sb.Append('"')
    $bs = 0
    foreach ($ch in $a.ToCharArray()) {
        if ($ch -eq '\') { $bs++; continue }
        if ($ch -eq '"') { [void]$sb.Append(('\' * ($bs * 2 + 1))); [void]$sb.Append('"'); $bs = 0; continue }
        if ($bs -gt 0) { [void]$sb.Append(('\' * $bs)); $bs = 0 }
        [void]$sb.Append($ch)
    }
    if ($bs -gt 0) { [void]$sb.Append(('\' * ($bs * 2))) }
    [void]$sb.Append('"')
    return $sb.ToString()
}
function Expand-Arg([string]$a, [switch]$Display) {
    $m = [regex]::Match($a, '^<<file:(.+)>>$')
    if ($m.Success) {
        if ($Display) { return "`$(Get-Content $($m.Groups[1].Value))" }
        $p = $m.Groups[1].Value
        if (-not (Test-Path $p)) { throw "missing input file $p" }
        return ([IO.File]::ReadAllText($p)).Trim()
    }
    return $a
}
function Show-Cmd($c) {
    if ($c.Kind -eq 'ps') { $o = ''; if ($c.Out -ne '') { $o = "  > $($c.Out)" }; return "[powershell] $($c.Desc)$o" }
    $parts = @(Quote-Arg $c.Exe)
    foreach ($a in $c.Args) { $parts += (Quote-Arg (Expand-Arg ([string]$a) -Display)) }
    $line = $parts -join ' '
    if ($c.Out -ne '') { if ($c.Err -ne '') { $line += "  > $($c.Out)  2> $($c.Err)" } else { $line += "  *> $($c.Out)" } }
    if ($c.Tag -ne '') { $line += "   (then the line '$($c.Tag) <code>')" }
    return $line
}
function Test-UnderOut([string]$p) {
    if ($p -eq '') { return $false }
    $full = [IO.Path]::GetFullPath($p)
    return ($full.StartsWith([IO.Path]::GetFullPath($OutRoot) + '\', [StringComparison]::OrdinalIgnoreCase))
}
function Append-Bytes([string]$path, [byte[]]$bytes) {
    if ($null -eq $bytes -or $bytes.Length -eq 0) { if (-not (Test-Path $path)) { [IO.File]::WriteAllBytes($path, [byte[]]@()) }; return }
    $fs = New-Object IO.FileStream($path, [IO.FileMode]::Append, [IO.FileAccess]::Write, [IO.FileShare]::Read)
    try { $fs.Write($bytes, 0, $bytes.Length) } finally { $fs.Close() }
}
function Ensure-Dir([string]$p) { if ($p -ne '') { $d = Split-Path $p -Parent; if ($d -ne '' -and -not (Test-Path $d)) { New-Item -ItemType Directory -Force $d | Out-Null } } }

function Invoke-ExeCmd($c, [int]$timeoutSec, [ref]$timedOut) {
    $tmpDir = PathJoin $RunnerDir 'tmp'; if (-not (Test-Path $tmpDir)) { New-Item -ItemType Directory -Force $tmpDir | Out-Null }
    $g = [guid]::NewGuid().ToString('N')
    $tOut = PathJoin $tmpDir "$g.out"; $tErr = PathJoin $tmpDir "$g.err"
    $code = -1
    try {
        $al = @(); foreach ($a in $c.Args) { $al += (Quote-Arg (Expand-Arg ([string]$a))) }
        $sp = @{ FilePath = $c.Exe; WorkingDirectory = $RepoRoot; NoNewWindow = $true; PassThru = $true; RedirectStandardOutput = $tOut; RedirectStandardError = $tErr }
        if ($al.Count -gt 0) { $sp.ArgumentList = ($al -join ' ') }
        $p = Start-Process @sp -ErrorAction Stop
        $null = $p.Handle
        $script:ChildPid = $p.Id
        $ms = [int][Math]::Min([double]$timeoutSec * 1000, [double][int]::MaxValue)
        if (-not $p.WaitForExit($ms)) {
            $timedOut.Value = $true
            & taskkill.exe /PID $p.Id /T /F 2>&1 | Out-Null
            $p.WaitForExit(15000) | Out-Null
        }
        else { $p.WaitForExit() }
        $code = $p.ExitCode
        if ($null -eq $code) { $code = -1 }
    }
    catch {
        [IO.File]::WriteAllText($tErr, "runner: could not start '$($c.Exe)': $($_.Exception.Message)`r`n")
        if (-not (Test-Path $tOut)) { [IO.File]::WriteAllText($tOut, '') }
        $code = 9009
    }
    finally { $script:ChildPid = 0 }
    $bo = [byte[]]@(); $be = [byte[]]@()
    if (Test-Path $tOut) { $bo = [IO.File]::ReadAllBytes($tOut); Remove-Item $tOut -Force -ErrorAction SilentlyContinue }
    if (Test-Path $tErr) { $be = [IO.File]::ReadAllBytes($tErr); Remove-Item $tErr -Force -ErrorAction SilentlyContinue }
    if ($c.Out -ne '') {
        Ensure-Dir $c.Out
        Append-Bytes $c.Out $bo
        if ($c.Err -ne '') { Ensure-Dir $c.Err; Append-Bytes $c.Err $be } else { Append-Bytes $c.Out $be }
        if ($c.Tag -ne '') { Append-Bytes $c.Out ([Text.Encoding]::ASCII.GetBytes("$($c.Tag) $code`r`n")) }
    }
    return $code
}
function Invoke-PsCmd($c) {
    $lines = @(); $code = 0
    try { $lines = @(& $c.Script $c.Data) } catch { $lines += "ERROR: $($_.Exception.Message)"; $code = 1 }
    if ($c.Out -ne '') { Ensure-Dir $c.Out; Add-Content -Path $c.Out -Value ($lines | ForEach-Object { [string]$_ }) -Encoding UTF8 }
    return $code
}
function Set-StepEnv([hashtable]$envs, [string[]]$prefixes) {
    $saved = @{}
    foreach ($pfx in $prefixes) {
        foreach ($item in @(Get-ChildItem Env: | Where-Object { $_.Name -like "$pfx*" })) {
            if (-not $saved.ContainsKey($item.Name)) { $saved[$item.Name] = $item.Value }
            Remove-Item "Env:$($item.Name)" -ErrorAction SilentlyContinue
        }
    }
    foreach ($k in $envs.Keys) {
        if (-not $saved.ContainsKey($k)) { $saved[$k] = [Environment]::GetEnvironmentVariable($k, 'Process') }
        $v = $envs[$k]
        if ($null -eq $v -or [string]$v -eq '') { Remove-Item "Env:$k" -ErrorAction SilentlyContinue } else { Set-Item "Env:$k" ([string]$v) }
    }
    return $saved
}
function Restore-StepEnv([hashtable]$saved) {
    foreach ($k in $saved.Keys) { $v = $saved[$k]; if ($null -eq $v) { Remove-Item "Env:$k" -ErrorAction SilentlyContinue } else { Set-Item "Env:$k" $v } }
}
function Get-GpuState {
    $st = @{ Ok = $false; FreeMiB = -1; TotalMiB = -1; UsedMiB = -1; OtherMiB = 0; Apps = ''; Note = '' }
    $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($null -eq $smi) { $st.Note = 'nvidia-smi not found'; return $st }
    try {
        $q = @(& nvidia-smi --query-gpu=memory.free,memory.total,memory.used --format=csv,noheader,nounits 2>$null)
        if ($q.Count -gt 0) { $f = $q[0] -split ','; $st.FreeMiB = [int]$f[0].Trim(); $st.TotalMiB = [int]$f[1].Trim(); $st.UsedMiB = [int]$f[2].Trim(); $st.Ok = $true }
        $apps = @(& nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>$null)
        $na = $false; $sum = 0; $list = @()
        foreach ($l in $apps) {
            if ($l.Trim() -eq '') { continue }
            $f = $l -split ','; $apid = [int]$f[0].Trim(); $mem = $f[1].Trim()
            if ($apid -eq $PID -or $apid -eq $script:ChildPid) { continue }
            if ($mem -match '^\d+$') { $sum += [int]$mem; $list += "$apid=$mem" } else { $na = $true; $list += "$apid=?" }
        }
        if ($na) { $sum = [Math]::Max($sum, $st.UsedMiB); $st.Note = 'per-process memory N/A (WDDM?): used the card total' }
        $st.OtherMiB = $sum
        if ($list.Count -gt 6) { $st.Apps = (($list[0..5] -join ' ') + " +$($list.Count - 6) more") } else { $st.Apps = ($list -join ' ') }
    }
    catch { $st.Note = "nvidia-smi failed: $($_.Exception.Message)" }
    return $st
}
function Get-FreeRamGiB {
    try { return [double](Get-CimInstance Win32_OperatingSystem -ErrorAction Stop).FreePhysicalMemory / 1MB } catch { return -1 }
}
function Test-Fit($s) {
    # returns '' when the step fits, else the reason
    $why = @()
    if ($s.MinFreeMiB -gt 0) {
        $g = Get-GpuState
        if ($g.Ok) { if ($g.FreeMiB -lt $s.MinFreeMiB) { $why += "needs $($s.MinFreeMiB) MiB free VRAM, $($g.FreeMiB) MiB free" } }
        else { Log "  (cannot read VRAM: $($g.Note); not checked)" }
    }
    if ($s.MinFreeRamGiB -gt 0) {
        $r = Get-FreeRamGiB
        if ($r -ge 0 -and $r -lt $s.MinFreeRamGiB) { $why += ("needs {0} GiB free RAM, {1:N1} GiB free" -f $s.MinFreeRamGiB, $r) }
    }
    return ($why -join '; ')
}
function Wait-Idle([int]$minutes) {
    $t0 = Get-Date
    while ($true) {
        $g = Get-GpuState; $r = Get-FreeRamGiB
        if (-not $g.Ok) { Log "  idle check: $($g.Note); treating the card as idle"; return @{ Idle = $true; Reason = $g.Note } }
        $busy = @()
        if ($g.OtherMiB -gt $IdleMiB) { $busy += "other GPU processes hold $($g.OtherMiB) MiB (> -IdleMiB $IdleMiB) [$($g.Apps)]" }
        if ($r -ge 0 -and $r -lt $IdleRamGiB) { $busy += ("free RAM {0:N1} GiB (< -IdleRamGiB {1})" -f $r, $IdleRamGiB) }
        if ($busy.Count -eq 0) { return @{ Idle = $true; Reason = ("idle: other GPU {0} MiB, free VRAM {1} MiB, free RAM {2:N1} GiB" -f $g.OtherMiB, $g.FreeMiB, $r) } }
        $el = ((Get-Date) - $t0).TotalMinutes
        if ($el -ge $minutes -or (Get-Date) -ge $Deadline) { return @{ Idle = $false; Reason = (($busy -join '; ') + (" after {0:N0} min" -f $el)) } }
        Log ("  waiting for the card ({0:N1}/{1} min): {2}" -f $el, $minutes, ($busy -join '; '))
        Start-Sleep -Seconds 30
    }
}
function Marker-Path($s) {
    if ($s.Phase -eq 'build') { return (PathJoin $BuildLogDir ".done\$($s.Id).json") }
    return (PathJoin (AD $s.Run $s.Area) ".done\$($s.Id).json")
}
function Read-Marker($s) { $p = Marker-Path $s; if (Test-Path $p) { try { return (Get-Content -Raw $p | ConvertFrom-Json) } catch { return $null } } return $null }
function Set-Result($s, [string]$result, [string]$reason, [double]$secs = 0, [string]$out = '', [string]$shared = '') {
    if ($out -eq '') { $out = $s.Out }
    $Results[$s.Id] = [ordered]@{ id = $s.Id; runs = ($s.Runs -join ','); area = $s.Area; phase = $s.Phase; result = $result; seconds = [Math]::Round($secs, 1);
        out = $out; reason = $reason; guide = $s.Guide; gpu = $shared; finished = (Get-Date).ToString('s') }
}
function Get-StepResult([string]$id) {
    if ($Results.Contains($id)) { return $Results[$id].result }
    $s = $null; foreach ($x in $script:Steps) { if ($x.Id -eq $id) { $s = $x } }
    if ($null -eq $s) { return 'UNKNOWN' }
    $m = Read-Marker $s; if ($null -ne $m) { return $m.result }
    return 'NOT RUN'
}
function Test-Needs($s, [switch]$Plan) {
    foreach ($n in $s.Needs) {
        if ($n -like 'key:*' -or $n -like 'file:*') {
            $key = $n.Substring($n.IndexOf(':') + 1)
            $v = KV $key
            if ($null -eq $v) { return "set $key in the models file ($(if ($ModelsPath -ne '') { $ModelsPath } else { 'none loaded: copy models.example.psd1 to models.psd1' }))" }
            if ($n -like 'file:*') { foreach ($part in ([string]$v -split ',')) { if (-not (Test-Path $part.Trim())) { return "$key = $part not found" } } }
        }
        elseif ($n -like 'step:*') {
            $id = $n.Substring(5)
            if ($Plan) { if ($SelIds.ContainsKey($id)) { continue } }
            $r = Get-StepResult $id
            if (@('PASS', 'INFO') -notcontains $r) { return "needs $id ($r)" }
        }
        else {
            # a build or prep step
            if ($Results.Contains($n)) {
                $r = $Results[$n].result
                if ($r -eq 'FAIL') { return "build $n failed, see log $($Results[$n].out)" }
                if ($r -eq 'SKIPPED') { return "build $n skipped: $($Results[$n].reason)" }
            }
        }
    }
    return ''
}
function Test-ExeMissing($s) {
    foreach ($c in $s.Cmds) {
        if ($c.Kind -eq 'exe' -and [IO.Path]::IsPathRooted($c.Exe) -and -not (Test-Path $c.Exe)) { return $c.Exe }
    }
    return ''
}
function Test-MarkerValid($s, $m) {
    if ($null -eq $m) { return $false }
    if ($Force) { return $false }
    if ($m.result -eq 'FAIL' -and $RetryFailed) { return $false }
    foreach ($n in $s.Needs) { if ($script:BuildChanged.ContainsKey($n) -and $script:BuildChanged[$n]) { return $false } }
    return $true
}

function Invoke-Step($s, [string]$gpuNote) {
    $script:CurStepStart = Get-Date
    Log "[$($s.Id)] start ($($s.Phase), $($s.Guide))"
    $paths = @{}
    foreach ($c in $s.Cmds) { foreach ($p in @($c.Out, $c.Err)) { if ($p -ne '' -and $null -ne $p) { $paths[$p] = $true } } }
    foreach ($p in $paths.Keys) { if ((Test-UnderOut $p) -and (Test-Path $p -PathType Leaf)) { Remove-Item -LiteralPath $p -Force } }
    $saved = Set-StepEnv $s.Env $s.ClearEnv
    $exits = @(); $timedOut = $false
    try {
        if ($null -ne $s.Sidecar) {
            Ensure-Dir (PathJoin (AD $s.Run $s.Area) 'x')
            try {
                $enc = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($s.Sidecar))
                $sc = Start-Process powershell -ArgumentList "-NoProfile -EncodedCommand $enc" -WindowStyle Hidden -PassThru
                Log "  sidecar pid $($sc.Id): $($s.Sidecar)"
            } catch { Log "  sidecar failed: $($_.Exception.Message)" }
        }
        foreach ($c in $s.Cmds) {
            $left = $s.TimeoutMin * 60 - ((Get-Date) - $script:CurStepStart).TotalSeconds
            if ($left -lt 1) { $timedOut = $true; break }
            Log "  > $(Show-Cmd $c)"
            if ($c.Kind -eq 'ps') { $code = Invoke-PsCmd $c }
            else { $to = $false; $code = Invoke-ExeCmd $c ([int]$left) ([ref]$to); if ($to) { $timedOut = $true } }
            $exits += $code
            if ($timedOut) { break }
            if ($code -ne 0 -and -not $c.Continue) { break }
        }
    }
    finally { Restore-StepEnv $saved }
    $secs = ((Get-Date) - $script:CurStepStart).TotalSeconds
    $text = ''
    if ($s.Out -ne '' -and (Test-Path $s.Out -PathType Leaf)) { try { $text = [IO.File]::ReadAllText($s.Out) } catch { } }
    if ($timedOut) { $res = "FAIL: timeout after $($s.TimeoutMin) min" }
    elseif ($null -ne $s.Pass) { try { $res = [string](& $s.Pass $text $exits $s) } catch { $res = "FAIL: pass rule error: $($_.Exception.Message)" } }
    else { $res = P-Default $text $exits }
    $m = [regex]::Match($res, '^(PASS|FAIL|INFO|MANUAL)\b[:\s]*(.*)$', 'Singleline')
    $result = 'INFO'; $note = $res
    if ($m.Success) { $result = $m.Groups[1].Value; $note = $m.Groups[2].Value.Trim() }
    if ($s.Phase -eq 'build') {
        $nBuild = @($s.Cmds | Where-Object { $_.Kind -eq 'exe' -and $_.Exe -eq 'cmake' -and ($_.Args -contains '--build') }).Count
        $nPy = @($s.Cmds | Where-Object { $_.Kind -eq 'exe' -and $_.Exe -ne 'cmake' }).Count
        $noWork = ([regex]::Matches($text, 'ninja: no work to do')).Count
        $script:BuildChanged[$s.Id] = -not ($nPy -eq 0 -and $nBuild -gt 0 -and $noWork -ge $nBuild)
    }
    Set-Result $s $result $note $secs $s.Out $gpuNote
    $mk = Marker-Path $s; Ensure-Dir $mk
    ([ordered]@{ id = $s.Id; result = $result; reason = $note; seconds = [Math]::Round($secs, 1); out = $s.Out; finished = (Get-Date).ToString('s'); gpu = $gpuNote } | ConvertTo-Json) | Set-Content -Path $mk -Encoding UTF8
    Log ("[{0}] {1} in {2:N0} s {3}" -f $s.Id, $result, $secs, $note)
}

# ------------------------------------------------------------------------------------------------------------------
# Summaries
# ------------------------------------------------------------------------------------------------------------------
function Rel([string]$p, [string]$base) {
    if ($p -eq '' -or $null -eq $p) { return '' }
    $fb = [IO.Path]::GetFullPath($base) + '\'
    $fp = [IO.Path]::GetFullPath($p)
    if ($fp.StartsWith($fb, [StringComparison]::OrdinalIgnoreCase)) { return $fp.Substring($fb.Length) }
    return $fp
}
function Get-Row($s) {
    if ($Results.Contains($s.Id)) { return $Results[$s.Id] }
    return [ordered]@{ id = $s.Id; runs = ($s.Runs -join ','); area = $s.Area; phase = $s.Phase; result = 'PENDING'; seconds = 0; out = $s.Out; reason = ''; guide = $s.Guide; gpu = ''; finished = '' }
}
function Write-Summaries {
    if ($DryRun) { return }
    $targets = @()
    foreach ($r in $Run) { $targets += @{ name = "run$r"; dir = (RunDir $r); steps = @($Sel | Where-Object { $_.Runs -contains $r }) } }
    $targets += @{ name = 'runner'; dir = $RunnerDir; steps = $Sel }
    foreach ($t in $targets) {
        if (-not (Test-Path $t.dir)) { New-Item -ItemType Directory -Force $t.dir | Out-Null }
        $rows = @(); foreach ($s in $t.steps) { $rows += (Get-Row $s) }
        $counts = [ordered]@{}; foreach ($row in $rows) { if (-not $counts.Contains($row.result)) { $counts[$row.result] = 0 }; $counts[$row.result]++ }
        $obj = [ordered]@{ run = $t.name; stamp = $Stamp; started = $StartTime.ToString('s'); updated = (Get-Date).ToString('s'); mode = (Get-ModeText);
            gpuFreed = $script:GpuFreed; gpuReason = $script:GpuReason; counts = $counts; steps = $rows }
        ($obj | ConvertTo-Json -Depth 6) | Set-Content -Path (PathJoin $t.dir 'summary.json') -Encoding UTF8
        $md = New-Object System.Collections.Generic.List[string]
        $md.Add("# V100 BigModels $($t.name): summary")
        $md.Add('')
        $md.Add("Started $($StartTime.ToString('yyyy-MM-dd HH:mm')), updated $((Get-Date).ToString('yyyy-MM-dd HH:mm')). Mode: $(Get-ModeText).")
        if ($null -ne $script:GpuFreed) { $md.Add("Idle wait: $(if ($script:GpuFreed) { 'card free' } else { 'card never became free' }) ($($script:GpuReason)).") }
        $md.Add('')
        $md.Add('| Result | Count |'); $md.Add('| --- | --- |')
        foreach ($k in $counts.Keys) { $md.Add("| $k | $($counts[$k]) |") }
        $md.Add('')
        $md.Add('| Step | Phase | Result | Time | Output | Reason / guide |'); $md.Add('| --- | --- | --- | --- | --- | --- |')
        foreach ($row in $rows) {
            $why = $row.reason
            if ($row.result -eq 'MANUAL' -or $row.result -eq 'SKIPPED' -or $row.result -eq 'PENDING') { $why = ("$($row.reason) ($($row.guide))").Trim() }
            if ($row.gpu -ne '' -and $null -ne $row.gpu) { $why = "$why [gpu: $($row.gpu)]" }
            $why = ($why -replace '\|', '/' -replace "`r?`n", ' ')
            $tm = ''; if ($row.seconds -gt 0) { $tm = '{0:N0} s' -f $row.seconds }
            $md.Add("| $($row.id) | $($row.phase) | $($row.result) | $tm | $(Rel $row.out $t.dir) | $why |")
        }
        $md | Set-Content -Path (PathJoin $t.dir 'SUMMARY.md') -Encoding UTF8
    }
}
function Get-ModeText {
    $m = @()
    if ($Unattended) { $m += 'unattended' }
    if ($SharedOnly) { $m += 'shared-only' }
    if ($m.Count -eq 0) { $m += 'attended' }
    return (($m -join ', ') + "; runs $($Run -join ','); phases $($Phase -join ','); -Jobs $Jobs; -IdleMiB $IdleMiB; -IdleRamGiB $IdleRamGiB; -IdleWaitMin $IdleWaitMin; -MaxHours $MaxHours")
}

# ------------------------------------------------------------------------------------------------------------------
# Plan (dry run)
# ------------------------------------------------------------------------------------------------------------------
function Get-PlanLine($s) {
    if ($null -ne $s.Manual) { return "MANUAL: $($s.Manual)" }
    $m = Read-Marker $s
    if ($s.Phase -ne 'build' -and (Test-MarkerValid $s $m)) { return "DONE (marker $($m.result), $($m.finished)); -Force to redo" }
    $n = Test-Needs $s -Plan
    if ($n -ne '') { return "SKIP: $n" }
    if ($null -ne $s.Gate) { $gr = & $s.Gate $s; if ($null -ne $gr) { return $gr } }
    $ex = Test-ExeMissing $s
    if ($ex -ne '') {
        $built = $false; foreach ($nn in $s.Needs) { if ($SelIds.ContainsKey($nn)) { $built = $true } }
        if (-not $built) { return "SKIP: missing $ex (run -Phase build)" }
    }
    if ($s.Phase -eq 'build') { return 'RUN (shared pass; CPU + RAM only)' }
    $mem = "needs $($s.MinFreeMiB) MiB VRAM / $($s.MinFreeRamGiB) GiB RAM"
    if (-not $s.NeedIdle) {
        if ($s.Phase -eq 'correct') {
            if ($s.MinFreeMiB -le $SharedBudgetMiB -and $s.MinFreeRamGiB -le $SharedBudgetRamGiB) { return "RUN (shared pass: fits beside the driver; $mem)" }
            if ($SharedOnly) { return "SKIP (-SharedOnly): $mem; more than the ~$SharedBudgetMiB MiB / $SharedBudgetRamGiB GiB left beside the driver" }
            return "RUN (deferred to pass 2, after the idle wait: $mem)"
        }
        if ($SharedOnly) { return 'SKIP (-SharedOnly)' }
        return "RUN (pass 2; no idle card needed; $mem)"
    }
    if ($SharedOnly) { return 'SKIP (-SharedOnly): needs the card free' }
    return "RUN (pass 2, needs the idle card; $mem)"
}
function Show-Plan {
    Write-Host "V100 BigModels runner: DRY RUN (nothing is built, run, written or deleted)"
    Write-Host "  repo      $RepoRoot"
    Write-Host "  models    $(if ($ModelsPath -ne '') { $ModelsPath } else { '(none: model steps skip)' })"
    Write-Host "  out       $OutRoot  (runs: $($Run | ForEach-Object { Split-Path (RunDir $_) -Leaf }))"
    Write-Host "  runner    $RunnerDir  (runner.log, runner-done.json, build\<id>.log, inputs\)"
    Write-Host "  mode      $(Get-ModeText)"
    Write-Host "  env       vcvars: cmd /c `"`"$VcVars`" -vcvars_ver=14.44 >nul && set`" ; CUDA_PATH=$CudaRoot ; PATH+=$CudaRoot\bin"
    Write-Host "  clocks    $(if ($LockOn) { 'nvidia-smi -lgc 1455 before the bench phase, -rgc at the end' } else { 'not locked' })"
    $g = Get-GpuState
    if ($g.Ok) { Write-Host ("  gpu now   free {0} / {1} MiB, other processes {2} MiB; free RAM {3:N1} GiB" -f $g.FreeMiB, $g.TotalMiB, $g.OtherMiB, (Get-FreeRamGiB)) } else { Write-Host "  gpu now   ($($g.Note))" }
    Write-Host ''
    Write-Host "Flow: pass 1 = builds + correctness steps that fit beside the driver; $(if ($SharedOnly) { 'then STOP (-SharedOnly)' } else { "then wait for the idle card (<= $IdleMiB MiB other, >= $IdleRamGiB GiB RAM free, up to $IdleWaitMin min); pass 2 = deferred correctness, bench, model" })."
    if ($DoReload) { if ($null -ne $rc -and "$rc" -ne '') { Write-Host "Finally: summaries, runner-done.json, then the reload command (detached): $(@($rc) -join ' ')" } else { Write-Host 'Finally: summaries, runner-done.json; no ReloadCommand set (nothing to reload)' } }
    Write-Host ''
    foreach ($s in $Sel) {
        $line = Get-PlanLine $s
        Write-Host ("[{0}] runs={1} area={2} phase={3} -> {4}" -f $s.Id, ($s.Runs -join ','), $s.Area, $s.Phase, $line)
        if ($null -eq $s.Manual) {
            if ($s.Env.Count -gt 0) { Write-Host ("    env: " + (($s.Env.Keys | Sort-Object | ForEach-Object { $v = $s.Env[$_]; if ($null -eq $v) { "$_=(unset)" } else { "$_=$v" } }) -join ' ')) }
            if ($s.ClearEnv.Count -gt 0) { Write-Host ("    clears: " + (($s.ClearEnv | ForEach-Object { "$_*" }) -join ' ')) }
            foreach ($c in $s.Cmds) { Write-Host "    cmd: $(Show-Cmd $c)" }
            if ($s.Out -ne '') { Write-Host "    out: $($s.Out)   timeout $($s.TimeoutMin) min" }
            if ($s.Note -ne '') { Write-Host "    note: $($s.Note)" }
        }
        else { Write-Host "    guide: $($s.Guide)" }
    }
    Write-Host ''
    Write-Host 'Step counts (selected):'
    $hdr = '{0,-8} {1,6} {2,8} {3,6} {4,6} {5,7} {6,7}' -f 'run', 'build', 'correct', 'bench', 'model', 'total', 'MANUAL'
    Write-Host $hdr
    foreach ($r in $Run) {
        $mine = @($Sel | Where-Object { $_.Runs -contains $r })
        $c = @{}; foreach ($p in 'build', 'correct', 'bench', 'model') { $c[$p] = @($mine | Where-Object { $_.Phase -eq $p }).Count }
        Write-Host ('{0,-8} {1,6} {2,8} {3,6} {4,6} {5,7} {6,7}' -f "run$r", $c.build, $c.correct, $c.bench, $c.model, $mine.Count, @($mine | Where-Object { $null -ne $_.Manual }).Count)
    }
    $c = @{}; foreach ($p in 'build', 'correct', 'bench', 'model') { $c[$p] = @($Sel | Where-Object { $_.Phase -eq $p }).Count }
    Write-Host ('{0,-8} {1,6} {2,8} {3,6} {4,6} {5,7} {6,7}' -f 'unique', $c.build, $c.correct, $c.bench, $c.model, $Sel.Count, @($Sel | Where-Object { $null -ne $_.Manual }).Count)
    $dec = @{}; foreach ($s in $Sel) { $k = ((Get-PlanLine $s) -split '[ :(]')[0]; if (-not $dec.ContainsKey($k)) { $dec[$k] = 0 }; $dec[$k]++ }
    Write-Host ('Plan outcome: ' + (($dec.Keys | Sort-Object | ForEach-Object { "$_ $($dec[$_])" }) -join ', '))
}

# ------------------------------------------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------------------------------------------
if ($DryRun) { Show-Plan; exit 0 }

New-Item -ItemType Directory -Force $RunnerDir, $BuildLogDir, $InputsDir | Out-Null
try { Start-Transcript -Path (PathJoin $RunnerDir 'runner-console.log') -Append | Out-Null } catch { }
$script:ChildPid = 0

function Import-VcVars {
    if (-not (Test-Path $VcVars)) { Log "vcvars not found: $VcVars (builds and ctest will likely fail)"; return $false }
    $lines = @(& cmd.exe /c "`"$VcVars`" -vcvars_ver=14.44 >nul && set" 2>$null)
    $n = 0
    foreach ($l in $lines) { $i = $l.IndexOf('='); if ($i -gt 0) { Set-Item -Path ("Env:" + $l.Substring(0, $i)) -Value $l.Substring($i + 1) -ErrorAction SilentlyContinue; $n++ } }
    $ok = ($null -ne $env:VCToolsVersion -and $env:VCToolsVersion -ne '')
    Log "vcvars: imported $n variables; VCToolsVersion=$($env:VCToolsVersion)"
    return $ok
}
function Start-Detached($cmd) {
    if ($cmd -is [array]) {
        $exe = [string]$cmd[0]; $rest = @(); if ($cmd.Count -gt 1) { $rest = @($cmd[1..($cmd.Count - 1)] | ForEach-Object { Quote-Arg ([string]$_) }) }
        $sp = @{ FilePath = $exe; PassThru = $true; WorkingDirectory = $RepoRoot }
        if ($rest.Count -gt 0) { $sp.ArgumentList = ($rest -join ' ') }
        return (Start-Process @sp)
    }
    $enc = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes([string]$cmd))
    return (Start-Process powershell -ArgumentList "-NoProfile -ExecutionPolicy Bypass -EncodedCommand $enc" -WorkingDirectory $RepoRoot -PassThru)
}
function Skip-Step($s, [string]$why) { Set-Result $s 'SKIPPED' $why; Log "[$($s.Id)] SKIPPED: $why"; Write-Summaries }

try {
    Log "runner start: $(Get-ModeText)"
    Log "repo $RepoRoot; out $OutRoot; models $(if ($ModelsPath -ne '') { $ModelsPath } else { '(none)' })"
    $vcOk = Import-VcVars
    $env:CUDA_PATH = $CudaRoot
    $env:PATH = "$CudaRoot\bin;$env:PATH"

    foreach ($s in $Sel) { if ($null -ne $s.Manual) { Set-Result $s 'MANUAL' $s.Manual } }
    Write-Summaries

    # one decision routine for both passes: returns 'run', or sets a result and returns 'done'
    function Prepare-Step($s) {
        if ($null -ne $s.Manual) { return 'done' }
        if ((Get-Date) -ge $Deadline) { $script:EndReason = 'maxhours'; Skip-Step $s "-MaxHours $MaxHours reached"; return 'done' }
        $m = Read-Marker $s
        if ($s.Phase -ne 'build' -and (Test-MarkerValid $s $m)) {
            Set-Result $s $m.result "marker: $($m.reason)" ([double]$m.seconds) ([string]$m.out) ([string]$m.gpu); Log "[$($s.Id)] $($m.result) (marker from $($m.finished))"; return 'done'
        }
        $n = Test-Needs $s; if ($n -ne '') { Skip-Step $s $n; return 'done' }
        if ($s.Phase -eq 'build' -and -not $vcOk -and @($s.Cmds | Where-Object { $_.Exe -eq 'cmake' -or $_.Exe -eq 'nvcc' -or $_.Exe -eq 'python' }).Count -gt 0 -and $s.Id -like 'build.*') {
            Skip-Step $s "vcvars import failed ($VcVars)"; return 'done'
        }
        if ($null -ne $s.Gate) {
            $gr = & $s.Gate $s
            if ($null -ne $gr) {
                if ($gr -like 'SKIP*') { Skip-Step $s ($gr -replace '^SKIP:\s*', ''); return 'done' }
                $note = $gr -replace '^INFO:\s*', ''; Set-Result $s 'INFO' $note; Log "[$($s.Id)] INFO: $note"
                $mk = Marker-Path $s; Ensure-Dir $mk
                ([ordered]@{ id = $s.Id; result = 'INFO'; reason = $note; seconds = 0; out = $s.Out; finished = (Get-Date).ToString('s') } | ConvertTo-Json) | Set-Content -Path $mk -Encoding UTF8
                Write-Summaries; return 'done'
            }
        }
        $ex = Test-ExeMissing $s; if ($ex -ne '') { Skip-Step $s "missing $ex (build it: -Phase build)"; return 'done' }
        return 'run'
    }
    function Run-Now($s) {
        $g = Get-GpuState
        $note = ''
        if ($g.Ok -and $s.Phase -ne 'build') { $note = "{0} MiB held by other processes" -f $g.OtherMiB; if ($g.OtherMiB -gt $IdleMiB) { $note = "shared: $note (timings not comparable)" } }
        Invoke-Step $s $note
        Write-Summaries
    }

    # ---- pass 1: builds + correctness that fits beside the driver ----
    $deferred = New-Object System.Collections.ArrayList
    foreach ($s in $Sel) {
        if ($s.Phase -eq 'build') {
            if ((Prepare-Step $s) -eq 'run') {
                $fit = Test-Fit $s
                if ($fit -ne '') { Skip-Step $s $fit } else { Run-Now $s }
            }
        }
    }
    foreach ($s in $Sel) {
        if ($s.Phase -ne 'correct' -or $s.NeedIdle) { continue }
        $depDeferred = $false
        foreach ($n in $s.Needs) { if ($n -like 'step:*') { foreach ($d in $deferred) { if ($d.Id -eq $n.Substring(5)) { $depDeferred = $true } } } }
        if ($depDeferred) { [void]$deferred.Add($s); Log "[$($s.Id)] deferred with the step it needs"; continue }
        if ((Prepare-Step $s) -ne 'run') { continue }
        $fit = Test-Fit $s
        if ($fit -eq '') { Run-Now $s }
        else { [void]$deferred.Add($s); Log "[$($s.Id)] deferred: $fit" }
    }

    $rest = @($Sel | Where-Object { $null -eq $_.Manual -and -not $Results.Contains($_.Id) -and $deferred -notcontains $_ -and $_.Phase -ne 'build' -and -not ($_.Phase -eq 'correct' -and -not $_.NeedIdle) })
    if ($SharedOnly) {
        foreach ($s in $deferred) { $why = Test-Fit $s; if ($why -eq '') { $why = 'deferred with a step that did not fit' }; Skip-Step $s "-SharedOnly: $why" }
        foreach ($s in $rest) { Skip-Step $s '-SharedOnly: needs the card free (run without -SharedOnly after the driver unloads)' }
        $script:EndReason = 'shared-only'
    }
    else {
        # ---- idle wait ----
        $needCard = ($deferred.Count -gt 0) -or (@($rest | Where-Object { $_.NeedIdle }).Count -gt 0)
        if ($needCard) {
            Log "waiting for the idle card: <= $IdleMiB MiB other, >= $IdleRamGiB GiB free RAM, up to $IdleWaitMin min"
            $w = Wait-Idle $IdleWaitMin
            $script:GpuFreed = $w.Idle; $script:GpuReason = $w.Reason
            Log "idle wait: $(if ($w.Idle) { 'free' } else { 'NOT free' }): $($w.Reason)"
            Write-Summaries
        }
        # ---- pass 2 ----
        foreach ($s in $deferred) {
            if ($Results.Contains($s.Id)) { continue }
            if ((Prepare-Step $s) -ne 'run') { continue }
            $fit = Test-Fit $s
            if ($fit -eq '') { Run-Now $s } else { Skip-Step $s $fit }
        }
        foreach ($s in $rest) {
            if ($Results.Contains($s.Id)) { continue }
            if ((Prepare-Step $s) -ne 'run') { continue }
            if ($s.NeedIdle) {
                if ($script:GpuFreed -eq $false) { Skip-Step $s "the card never became idle: $($script:GpuReason)"; continue }
                $w = Wait-Idle 0
                if (-not $w.Idle) {
                    $w = Wait-Idle $IdleWaitMin
                    if (-not $w.Idle) { $script:GpuFreed = $false; $script:GpuReason = $w.Reason; Skip-Step $s "the card is busy again: $($w.Reason)"; continue }
                }
                if ($s.Phase -eq 'bench' -and $LockOn -and -not $script:ClocksLocked) {
                    $o = & nvidia-smi -lgc 1455 2>&1
                    if ($LASTEXITCODE -eq 0) { $script:ClocksLocked = $true; Log "clocks locked: nvidia-smi -lgc 1455" }
                    else { Log "WARNING: nvidia-smi -lgc 1455 failed (exit $LASTEXITCODE; admin needed?): $o. Continuing unlocked." }
                    $script:ClocksLocked = $true   # try once
                }
            }
            $fit = Test-Fit $s
            if ($fit -ne '') { Skip-Step $s $fit; continue }
            Run-Now $s
        }
    }
}
catch {
    $script:EndReason = 'error'
    Log "RUNNER ERROR: $($_.Exception.Message) at $($_.InvocationInfo.PositionMessage)"
}
finally {
    if ($script:ClocksLocked -and $LockOn) { $o = & nvidia-smi -rgc 2>&1; Log "clocks reset: nvidia-smi -rgc (exit $LASTEXITCODE)" }
    foreach ($s in $Sel) { if (-not $Results.Contains($s.Id)) { Set-Result $s 'SKIPPED' "not reached (runner ended: $($script:EndReason))" } }
    try { Write-Summaries } catch { Log "summary write failed: $($_.Exception.Message)" }
    $counts = [ordered]@{}; foreach ($k in $Results.Keys) { $r = $Results[$k].result; if (-not $counts.Contains($r)) { $counts[$r] = 0 }; $counts[$r]++ }
    $sumPaths = @(); foreach ($r in $Run) { $sumPaths += (PathJoin (RunDir $r) 'SUMMARY.md'); $sumPaths += (PathJoin (RunDir $r) 'summary.json') }
    $sumPaths += (PathJoin $RunnerDir 'SUMMARY.md'); $sumPaths += (PathJoin $RunnerDir 'summary.json')
    $done = [ordered]@{ finished = (Get-Date).ToString('s'); started = $StartTime.ToString('s'); endReason = $script:EndReason; mode = (Get-ModeText);
        gpuFreed = $script:GpuFreed; gpuReason = $script:GpuReason; counts = $counts; summaries = $sumPaths; log = $RunnerLog; reload = '' }
    if ($DoReload -and $null -ne $rc -and "$rc" -ne '') {
        try { $p = Start-Detached $rc; $done.reload = "started pid $($p.Id): $(@($rc) -join ' ')"; Log "reload command started (pid $($p.Id)): $(@($rc) -join ' ')" }
        catch { $done.reload = "FAILED: $($_.Exception.Message)"; Log "reload command FAILED: $($_.Exception.Message)" }
    }
    elseif ($DoReload) { $done.reload = 'no ReloadCommand set'; Log 'no ReloadCommand set: nothing to reload' }
    try { ($done | ConvertTo-Json -Depth 5) | Set-Content -Path (PathJoin $RunnerDir 'runner-done.json') -Encoding UTF8 } catch { }
    Write-Host ''
    Write-Host '==== summary ===='
    foreach ($k in $Results.Keys) { $r = $Results[$k]; Write-Host ('{0,-34} {1,-8} {2}' -f $r.id, $r.result, $r.reason) }
    Write-Host ('counts: ' + (($counts.Keys | ForEach-Object { "$_ $($counts[$_])" }) -join ', '))
    Write-Host "summaries: $($sumPaths -join '; ')"
    try { Stop-Transcript | Out-Null } catch { }
}
