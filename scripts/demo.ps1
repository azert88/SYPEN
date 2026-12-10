# Start SYPEN for recording a demo: the same platform as up.ps1, with the stream clock kept moving while the agent
# investigates (one step every 10-30 s instead of 120-600 s). Stop with Ctrl+C. For the jury's normal run use up.ps1.
$env:SYPEN_DEMO_FAST = "1"
& "$PSScriptRoot\up.ps1" @args
