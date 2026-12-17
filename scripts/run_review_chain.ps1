# P2 review experiments (2026-12-17), run one at a time so HiGHS has the memory to itself.
$ErrorActionPreference = "Continue"
$env:PYTHONUNBUFFERED = "1"
$py = "C:\Users\Prakash\shield\.venv\Scripts\python.exe"
$s = "C:\Users\Prakash\shield\scripts"
$o = "D:\shield_run\outputs_v5\p2"
Set-Location $s
& $py "$s\134_p2_quota_sweep_displacement.py" *> "$o\quota_sweep.log"
foreach ($n in "AttMpls", "Surfnet", "Geant2012") {
    & $py "$s\131_p2_robust_without_iot23.py" --one $n *> "$o\robust_no_iot23_$n.log"
}
& $py "$s\131_p2_robust_without_iot23.py" *> "$o\robust_no_iot23.log"
"CHAIN DONE" | Out-File "$o\review_chain.done"
