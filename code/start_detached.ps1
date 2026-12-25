# Start code\queue_p2.py as a process that outlives Claude and this shell (run from anywhere).
# Stop cleanly: create synthetic-data-size\STOP. Resume: run this again.
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path (Split-Path -Parent $root) "small-model-gear-cad\.venv\Scripts\python.exe"
New-Item -ItemType Directory -Force (Join-Path $root "logs") | Out-Null
$log = Join-Path $root "logs\detached_stdout.log"
$cmd = "cmd.exe /c set PYTHONIOENCODING=utf-8 && `"$py`" `"$root\code\queue_p2.py`" >> `"$log`" 2>&1"
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine = $cmd; CurrentDirectory = $root}
if ($r.ReturnValue -ne 0) { throw "Win32_Process Create failed: $($r.ReturnValue)" }
"started pid $($r.ProcessId) at $(Get-Date -Format 'yyyy-MM-dd HH:mm'); log $log"
