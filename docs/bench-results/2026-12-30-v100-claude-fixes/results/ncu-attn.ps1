$w='C:\Users\Fox\Documents\Strata\Workspace'
$r="$w\strata\results"
$ncu="$w\cuda-tools\nsight_compute-windows-x86_64-2025.1.0.14-archive\nsight-compute\2025.1.0\target\windows-desktop-win7-x64\ncu.exe"
$env:Path='C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin;'+$env:Path
foreach ($side in 'base','head') {
  $bin = if ($side -eq 'base') { "$w\strata-base\build-ling32\Release\ling32_mla_exp_test.exe" } else { "$w\strata\build-ling32\Release\ling32_mla_exp_test.exe" }
  & $ncu --kernel-name regex:mla_exp_attn_kernel --launch-skip 4 --launch-count 1 --clock-control none --force-overwrite `
       --section SpeedOfLight --section ComputeWorkloadAnalysis --section MemoryWorkloadAnalysis `
       --section MemoryWorkloadAnalysis_Tables --section SchedulerStats --section WarpStateStats `
       --section Occupancy --section LaunchStats --section InstructionStats --section SourceCounters `
       --import-source yes -o "$r\$side-attn" $bin bench-only *> "$r\$side-attn-import.log"
  & $ncu --import "$r\$side-attn.ncu-rep" --page raw --csv 2>&1 | Out-File "$r\$side-attn-raw.csv"
  & $ncu --import "$r\$side-attn.ncu-rep" --page details --csv 2>&1 | Out-File "$r\$side-attn-details.csv"
  "=== $side sections exit $LASTEXITCODE ===" >> "$r\$side-attn-import.log"
}
