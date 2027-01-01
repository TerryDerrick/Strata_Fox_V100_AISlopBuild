$w='C:\Users\Fox\Documents\Strata\Workspace'
$r="$w\strata\results"
$nsys="$w\cuda-tools\nsight_compute-windows-x86_64-2025.1.0.14-archive\nsight-compute\2025.1.0\host\target-windows-x64\nsys.exe"
$env:Path="$w\cuda-tools\cuda128\bin;"+$env:Path
$bin = "$w\strata\build-ling32-nokpref\Release\ling32_mla_exp_test.exe"
$env:STRATA_L32_MLA_WARPS70='4'
& $nsys profile -o "$r\w4-nsys" --stats=true $bin bench-only 2>&1 | Out-File "$r\w4-nsys-stats.txt"
Remove-Item Env:STRATA_L32_MLA_WARPS70
& $nsys profile -o "$r\w8-nsys" --stats=true $bin bench-only 2>&1 | Out-File "$r\w8-nsys-stats.txt"
"nsys done w4/w8"
