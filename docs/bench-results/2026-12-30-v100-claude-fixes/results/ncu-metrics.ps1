$w='C:\Users\Fox\Documents\Strata\Workspace'
$r="$w\strata\results"
$ncu="$w\cuda-tools\nsight_compute-windows-x86_64-2025.1.0.14-archive\nsight-compute\2025.1.0\target\windows-desktop-win7-x64\ncu.exe"
$M='gpu__time_duration.sum,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active,sm__inst_executed_pipe_tensor.sum,smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct,smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct,smsp__warp_issue_stalled_barrier_per_warp_active.pct,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_wait_per_warp_active.pct,smsp__warp_issue_stalled_not_selected_per_warp_active.pct,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum,l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum,l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum,sm__warps_active.avg.pct_of_peak_sustained_active,launch__registers_per_thread,launch__shared_mem_per_block_dynamic,launch__occupancy_limit_shared_mem,launch__occupancy_limit_registers,lts__t_sector_hit_rate.pct,dram__throughput.avg.pct_of_peak_sustained_elapsed'
$env:Path='C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin;'+$env:Path
foreach ($side in 'base','head') {
  $bin = if ($side -eq 'base') { "$w\strata-base\build-ling32\Release\ling32_mla_exp_test.exe" } else { "$w\strata\build-ling32\Release\ling32_mla_exp_test.exe" }
  & $ncu --kernel-name regex:mla_exp_attn_kernel --launch-skip 4 --launch-count 1 --clock-control none --csv --metrics $M $bin bench-only 2>&1 | Out-File "$r\$side-metrics.csv"
  "=== $side exit $LASTEXITCODE ==="
  Get-Content "$r\$side-metrics.csv" | Select-String '"mla_exp_attn' | Select-Object -First 6 | ForEach-Object Line
}
