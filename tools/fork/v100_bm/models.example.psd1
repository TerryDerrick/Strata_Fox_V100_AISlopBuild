# Per-box settings for tools/fork/v100_bm/run_bm.ps1 (V100 BigModels runs A, B, C).
#
# Copy this file to tools/fork/v100_bm/models.psd1 (run_bm.ps1 loads that file when -Models is not given) and edit the paths.
# One key per placeholder in the guides (docs/v100-bigmodels/*.md); the comment names the guide and the placeholder.
# A key left empty ('' or @()) makes the steps that need it SKIPPED with "set <key> in the models file".
# A path that does not exist makes them SKIPPED with "<key> = <path> not found", so the example paths below are harmless.
@{
    # ---- the driving model ----------------------------------------------------------------------------------------
    # The owner's command that starts the driving model (the LLM agent that runs these tests on the same V100).
    # run_bm.ps1 starts it detached at the very end (after SUMMARY.md / runner-done.json), with -Unattended or when
    # -ReloadCommand is given. A string runs through "powershell -EncodedCommand"; an array is @(exe, arg, arg, ...).
    # Examples:
    #   ReloadCommand = 'C:\strata\start-driver.bat'
    #   ReloadCommand = @('C:\strata\strata-engine.exe', '--serve', '--config', 'C:\strata\driver.json')
    ReloadCommand    = ''

    # ---- ds-official.md (Run B) -----------------------------------------------------------------------------------
    DsOfficialM      = 'D:\models\deepseek41'   # $M   : the folder that holds official\, the dspark/mmproj GGUFs and the IQ2_XXS shards
    DsOfficialOFF    = ''                       # $OFF : default "$M\official"
    DsOfficialGG     = ''                       # $GG  : default "$M\DeepSeek-V4.1-Flash-1214-Official-FP8.gguf" (the repack output)
    DsOfficialEG     = ''                       # $EG  : default "$OFF\model-00047-of-00048.safetensors,$OFF\model-00048-of-00048.safetensors"

    # ---- ds-perf.md (Runs A, B, C) --------------------------------------------------------------------------------
    DsPerfM          = 'D:\models\dsv41-iq2xxs\DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00005.gguf'   # $M : the first IQ2_XXS shard
    DsPerfE          = ''                       # $E : the Engram file the box already uses (IQ4_NL, 103 GiB)
    DsPerfMirror     = ''                       # BM-S4a: the second drive's copy, e.g. 'E:\dsv41-iq2xxs' (empty = skip mirror / mir-t16)

    # ---- ling32-glimmer.md (Run A) --------------------------------------------------------------------------------
    L32              = ''                       # $L32 : full path of Ling-3.2-Air-SQ-96.strata
    MTP              = ''                       # $MTP : full path of Ling-3.2-Air-MTP.strata
    GQ4              = ''                       # $GQ4 : Muse-Glimmer 1.5 30B UD-Q4_K_XL .gguf
    GQ6              = ''                       # $GQ6 : UD-Q6_K_XL .gguf
    GQ8              = ''                       # $GQ8 : Q8_0 .gguf

    # ---- nemochonk.md (Runs A, C) ---------------------------------------------------------------------------------
    NcU              = ''                       # $U : <path printed by "strata models explain nemochonk/Ultra">\NemoChonk-Nano-95B-A7B-Ultra.strata
    NcWinDirectFile  = 'D:\ncx_wd_test.bin'     # ncx_win_direct_test's scratch file: a path on the SSD that holds the packs (empty = temp folder)

    # ---- hy4-inkling.md (Runs A, B) -------------------------------------------------------------------------------
    HY4SQ            = 'D:\models\Hy4-Flash-SQ-128.strata'                   # $HY4SQ  : Hy4-Flash SQ .strata pack (SQ-128 or SQ-64)
    HY4ENG           = 'D:\models\Engram-Q8.strata'                          # $HY4ENG : the Engram file that ships with it
    HY4GG            = 'D:\models\Hy4.1-Flash-Q4_K_M-00001-of-00004.gguf'    # $HY4GG  : Hy4.1-Flash Q4_K_M GGUF, first shard
    HY4PACK          = 'D:\models\hy4pack'                                   # $HY4PACK: the pack directory of the GGUF engine (--pack)
    INK              = 'D:\models\Inkling-2-Mini-SQ.strata'                  # $INK    : Inkling-2-Mini SQ .strata (S_K experts)
    INKDF2           = ''                       # $INKDF2 : dflash2.safetensors; empty = the one beside the model (else sets STRATA_INK_DFLASH2)
    IdsTxt           = ''                       # ids.txt : a token-id prompt file (~512 ids) for strata-hy4 --tokens and strata-inkling --prompt-ids @ids.txt
    InkBenchCorpus   = ''                       # optional STRATA_INK_BENCH_CORPUS for the Inkling --bench runs
    Hy4GgufBenchArgs = @()                      # BM-H1 "<your usual 8K-prompt bench arguments>", one array element per argument
    WinsatDrive      = 'D'                      # BM-H1 "winsat disk -seq -read -drive D": the drive letter of the model SSD
}
