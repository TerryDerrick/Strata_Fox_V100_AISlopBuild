$w='C:\Users\Fox\Documents\Strata\Workspace'
$r="$w\strata\results"
$nsys=(Get-ChildItem "$w\cuda-tools" -Recurse -Filter nsys.exe | Select-Object -First 1).FullName
$env:Path='C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin;'+$env:Path
foreach ($side in 'base','head') {
  $bin = if ($side -eq 'base') { "$w\strata-base\build-ling32\Release\ling32_mla_exp_test.exe" } else { "$w\strata\build-ling32\Release\ling32_mla_exp_test.exe" }
  & $nsys profile -o "$r\$side-nsys" --stats=true --force-overwrite true $bin bench-only *> "$r\$side-nsys-stats.txt"
  "=== $side nsys exit $LASTEXITCODE ==="
}
