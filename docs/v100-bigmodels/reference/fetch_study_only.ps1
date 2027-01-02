<#
.SYNOPSIS
    Downloads study-only material for the sm_70 comparisons into reference\study-only\. That folder is git-ignored, so none
    of this is ever committed or pushed: the repository is public, and this material may not be redistributed.

.DESCRIPTION
    -What papers   arXiv papers (arXiv's licence: no redistribution)
    -What blog     the LMSYS SGLang SSD Expert Pack post (no licence stated, so all rights reserved)
    -What 1catai   1CatAI's repositories (MITNC-1.0).
                   Their licence names Anthropic, Claude and Claude Code as Excluded Parties, and reserves all rights
                   against them, including access.
                   - Run this part yourself. A Claude session must not run it, or read what it downloads.
                   - Use for your own study only. No code from it goes into Fox.
                   - The licence's notice and Section 2 must stay with any copy.

    Default: papers,blog (the safe set). Ask for 1catai explicitly.

.EXAMPLE
    powershell -NoProfile -File docs\v100-bigmodels\reference\fetch_study_only.ps1
    powershell -NoProfile -File docs\v100-bigmodels\reference\fetch_study_only.ps1 -What 1catai
#>
param([string]$What = 'papers,blog')

$ErrorActionPreference = 'Stop'
$want = @($What -split ',' | ForEach-Object { $_.Trim().ToLower() } | Where-Object { $_ -ne '' })
$root = Join-Path $PSScriptRoot 'study-only'
New-Item -ItemType Directory -Force -Path $root | Out-Null
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$ua = 'generic-client'

function Get-StudyFile([string]$Url, [string]$Dest) {
    if (Test-Path $Dest) { Write-Host "  have $([IO.Path]::GetFileName($Dest))"; return }
    Write-Host "  get  $Url"
    try { Invoke-WebRequest -Uri $Url -OutFile $Dest -UserAgent $ua -UseBasicParsing }
    catch { Write-Warning "  failed: $Url ($($_.Exception.Message))" }
}

if ($want -contains 'papers') {
    $dir = Join-Path $root 'papers'; New-Item -ItemType Directory -Force -Path $dir | Out-Null
    Write-Host 'arXiv papers -> study-only\papers'
    $papers = [ordered]@{
        '2601.17063-FlashMoE-ssd-cache-replacement'        = 'https://arxiv.org/pdf/2601.17063'
        '2410.22134-ProMoE-proactive-caching'              = 'https://arxiv.org/pdf/2410.22134'
        '2401.14361-MoE-Infinity-activation-aware-offload' = 'https://arxiv.org/pdf/2401.14361'
        '2508.06978-SSD-offload-energy'                    = 'https://arxiv.org/pdf/2508.06978'
        '2502.12784-SparkAttention-volta-mha'              = 'https://arxiv.org/pdf/2502.12784'
        '2410.16663-FastAttention-fa2-volta'               = 'https://arxiv.org/pdf/2410.16663'
        '1804.06826-Dissecting-Volta-microbenchmarks'      = 'https://arxiv.org/pdf/1804.06826'
        '1803.04014-Markidis-tensor-core-programmability'  = 'https://arxiv.org/pdf/1803.04014'
        '2508.15601-TurboMind-mixed-precision'             = 'https://arxiv.org/pdf/2508.15601'
    }
    foreach ($k in $papers.Keys) { Get-StudyFile $papers[$k] (Join-Path $dir "$k.pdf") }
}

if ($want -contains 'blog') {
    $dir = Join-Path $root 'blog'; New-Item -ItemType Directory -Force -Path $dir | Out-Null
    Write-Host 'LMSYS blog -> study-only\blog'
    Get-StudyFile 'https://lmsys.org/blog/2026-08-29-sglang-ssd-expert-pack/' (Join-Path $dir 'lmsys-2026-08-29-sglang-ssd-expert-pack.html')
}

if ($want -contains '1catai') {
    $dir = Join-Path $root '1catai'; New-Item -ItemType Directory -Force -Path $dir | Out-Null
    Write-Host '1CatAI repositories (MITNC-1.0) -> study-only\1catai'
    Write-Host '  Licence: Anthropic / Claude / Claude Code are Excluded Parties. Do not let a Claude session read this folder.'
    foreach ($r in @('1Cat-vLLM', '1CatRT')) {
        $d = Join-Path $dir $r
        if (Test-Path $d) { Write-Host "  have $r"; continue }
        git clone --depth 1 "https://github.com/1CatAI/$r.git" $d
    }
    Set-Content -Path (Join-Path $dir 'DO-NOT-USE.md') -Encoding utf8 -Value @'
# 1CatAI sources: study only

- Licence: MITNC-1.0 (the LICENSE file in each repository). Its Section 2 excludes Anthropic, Claude and Claude Code from any
  rights, including access.
- **Claude sessions must not read, search or open anything in this folder.**
- Never copy code from here into Fox; ideas only, described in your own words.
- This folder is git-ignored and must never be committed: any copy must carry the licence notice and Section 2.
'@
}

Write-Host "done: $root (git-ignored)"
