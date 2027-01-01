$w='C:\Users\Fox\Documents\Strata\Workspace'
$r="$w\strata\results"
$ncu="$w\cuda-tools\nsight_compute-windows-x86_64-2025.1.0.14-archive\nsight-compute\2025.1.0\target\windows-desktop-win7-x64\ncu.exe"
$M='gpu__time_duration.sum,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active,sm__inst_executed_pipe_tensor.sum,smsp__warp_issue_stalled_wait_per_warp_active.pct,smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_barrier_per_warp_active.pct,smsp__warp_issue_stalled_no_instruction_per_warp_active.pct,smsp__warp_issue_stalled_lg_throttle_per_warp_active.pct,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum,sm__warps_active.avg.pct_of_peak_sustained_active,launch__registers_per_thread,launch__shared_mem_per_block_dynamic,launch__occupancy_limit_shared_mem,launch__occupancy_limit_registers,lts__t_sector_hit_rate.pct,dram__throughput.avg.pct_of_peak_sustained_elapsed'
$env:Path='C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin;'+$env:Path
$env:STRATA_L32_MLA_WARPS70='8'
Start-Transcript -Path "$r\ncu-run14-transcript.txt" -Force | Out-Null
foreach ($t in @(@('head',"$w\strata\build-ling32\Release\ling32_mla_exp_test.exe"), @('ppall',"$w\strata\build-ling32-ppall\Release\ling32_mla_exp_test.exe"), @('cgx',"$w\strata\build-ling32-cgx\Release\ling32_mla_exp_test.exe"))) {
  $name=$t[0]; $bin=$t[1]
  & $ncu --force-overwrite --kernel-name regex:mla_exp_attn70_kernel --launch-skip 4 --launch-count 1 --clock-control none --csv --metrics $M $bin bench-only 2>&1 | Out-File "$r\$name-metrics.csv"
  & $ncu --force-overwrite --kernel-name regex:mla_exp_attn70_kernel --launch-skip 4 --launch-count 1 --clock-control none --section WarpStateStats --section SourceCounters --import-source yes -o "$r\$name" $bin bench-only 2>&1 | Out-Null
  & $ncu --import "$r\$name.ncu-rep" --page source --print-source sass --csv > "$r\$name-source.csv" 2>&1
  "$name ncu done"
}
Stop-Transcript | Out-Null
