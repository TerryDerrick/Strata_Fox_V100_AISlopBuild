# Section 6 bisect: which Claude-Fixes commit first changes the parity bytes on sm_70.
$ErrorActionPreference = 'Continue'
$w = 'C:\Users\Fox\Documents\Strata\Workspace'
$r = "$w\strata\results"
$env:Path = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin;' + $env:Path
foreach ($c in 'ca27bc9','aa1c38e','29ea6a0','3af57b9','fd61704','2f507d8','b8c5d04') {
  $t = "$w\strata-$c"
  if (-not (Test-Path $t)) { git -C "$w\strata" worktree add -f $t $c *> $null }
  git -C $t checkout Claude-Fixes -- engine/tests/ling32/ling32_mla_exp_test.cu
  cmake -S "$t\engine\src\ling32" -B "$t\build-ling32" -G "Visual Studio 17 2022" -A x64 -T cuda="C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8" -DCMAKE_CUDA_ARCHITECTURES=70 -DLING32_CUDA=ON -DLING32_CUDA_ARCH=70 *> $null
  cmake --build "$t\build-ling32" --config Release --target ling32_mla_exp_test -j 8 *> $null
  "===== $c ====="
  & "$t\build-ling32\Release\ling32_mla_exp_test.exe" check "$r\base.bin" 2>&1 | ForEach-Object { "$_" }
}
