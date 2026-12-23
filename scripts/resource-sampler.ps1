param([int]$ParentProcessId, [int]$IntervalMs = 10000, [int]$Samples = 0)

# One persistent, read-only helper. No generated code, administrator rights or
# system cache/priority changes. The parent process handle also prevents orphans.
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
if ($IntervalMs -lt 1000 -or ($ParentProcessId -le 0 -and $Samples -le 0)) { throw 'Invalid sampler lifetime' }
$owner = if ($ParentProcessId -gt 0) { [Diagnostics.Process]::GetProcessById($ParentProcessId) } else { $null }
$nvidia = Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue

function Numeric($value) {
    if ($null -eq $value) { return $null }
    [double]$parsed = 0
    if ([double]::TryParse([string]$value, [Globalization.NumberStyles]::Float, [Globalization.CultureInfo]::InvariantCulture, [ref]$parsed)) { return $parsed }
    return $null
}

function NvidiaSnapshot {
    if (-not $nvidia) { return @() }
    $info = New-Object Diagnostics.ProcessStartInfo
    $info.FileName = $nvidia.Source
    $info.Arguments = '--query-gpu=uuid,memory.total,memory.used,utilization.gpu --format=csv,noheader,nounits'
    $info.UseShellExecute = $false
    $info.CreateNoWindow = $true
    $info.RedirectStandardOutput = $true
    $info.RedirectStandardError = $true
    $proc = New-Object Diagnostics.Process
    $proc.StartInfo = $info
    try {
        [void]$proc.Start()
        $output = $proc.StandardOutput.ReadToEndAsync()
        $errors = $proc.StandardError.ReadToEndAsync()
        if (-not $proc.WaitForExit(2000)) { $proc.Kill(); throw 'nvidia-smi timed out' }
        if ($proc.ExitCode -ne 0) { throw ('nvidia-smi exited: ' + $proc.ExitCode) }
        foreach ($line in ($output.Result -split "`n")) {
            $fields = $line.Trim() -split ','
            if ($fields.Length -ne 4) { continue }
            $total = Numeric $fields[1]
            $used = Numeric $fields[2]
            [ordered]@{ id=$fields[0].Trim(); totalBytes=$(if ($null -ne $total) { $total * 1MB } else { $null });
                usedBytes=$(if ($null -ne $used) { $used * 1MB } else { $null }); busyPercent=(Numeric $fields[3]) }
        }
    } finally { $proc.Dispose() }
}

try {
    $iteration = 0
    while ($null -eq $owner -or -not $owner.HasExited) {
        $clock = [Diagnostics.Stopwatch]::StartNew()
        $self = [Diagnostics.Process]::GetCurrentProcess()
        $cpuBefore = $self.TotalProcessorTime.TotalMilliseconds
        $errors = @()
        $memory = $null; $cache = $null; $disk = $null; $gpus = @(); $nvidiaGpus = @()
        try {
            $m = Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory
            $standby = @($m.StandbyCacheCoreBytes, $m.StandbyCacheNormalPriorityBytes, $m.StandbyCacheReserveBytes) | Where-Object { $null -ne $_ }
            $memory = [ordered]@{ availableBytes=(Numeric $m.AvailableBytes); committedBytes=(Numeric $m.CommittedBytes);
                commitLimitBytes=(Numeric $m.CommitLimit); cacheResidentBytes=(Numeric $m.SystemCacheResidentBytes);
                standbyBytes=$(if ($standby.Count) { ($standby | Measure-Object -Sum).Sum } else { $null });
                pageReadsPerSec=(Numeric $m.PageReadsPersec); pagesInputPerSec=(Numeric $m.PagesInputPersec);
                pagesOutputPerSec=(Numeric $m.PagesOutputPersec) }
        } catch { $errors += 'memory: ' + $_.Exception.Message }
        try {
            $c = Get-CimInstance Win32_PerfFormattedData_PerfOS_Cache
            $cache = [ordered]@{ copyReadsPerSec=(Numeric $c.CopyReadsPersec);
                copyReadHitsPercent=$(if ($c.CopyReadsPersec -gt 0) { Numeric $c.CopyReadHitsPercent } else { $null });
                dataMapsPerSec=(Numeric $c.DataMapsPersec);
                dataMapHitsPercent=$(if ($c.DataMapsPersec -gt 0) { Numeric $c.DataMapHitsPercent } else { $null }) }
        } catch { $errors += 'cache: ' + $_.Exception.Message }
        try {
            $d = Get-CimInstance Win32_PerfFormattedData_PerfDisk_PhysicalDisk -Filter "Name='_Total'"
            $disk = [ordered]@{ readsPerSec=(Numeric $d.DiskReadsPersec);
                busyPercent=$(if ($null -ne $d.PercentIdleTime) { [Math]::Min(100, [Math]::Max(0, 100.0 - $d.PercentIdleTime)) } else { $null }) }
        } catch { $errors += 'disk: ' + $_.Exception.Message }
        try {
            $engines = @{}
            Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUEngine -Filter 'UtilizationPercentage > 0' | ForEach-Object {
                $key = $_.Name -replace '^pid_[0-9]+_', ''
                $engines[$key] += [double]$_.UtilizationPercentage
            }
            $busy = @{}
            foreach ($engine in $engines.Keys) {
                $adapter = $engine -replace '_eng_[0-9]+_engtype_.+$', ''
                $busy[$adapter] = [Math]::Min(100, [Math]::Max([double]$busy[$adapter], $engines[$engine]))
            }
            $gpus = @(Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory | ForEach-Object {
                [ordered]@{ id=$_.Name; busyPercent=[double]$busy[$_.Name]; dedicatedUsedBytes=(Numeric $_.DedicatedUsage);
                    sharedUsedBytes=(Numeric $_.SharedUsage); committedBytes=(Numeric $_.TotalCommitted) }
            })
        } catch { $errors += 'gpu: ' + $_.Exception.Message }
        try { $nvidiaGpus = @(NvidiaSnapshot) } catch { $errors += 'gpu-capacity: ' + $_.Exception.Message }
        $self.Refresh()
        $row = [ordered]@{ at=[DateTime]::UtcNow.ToString('o'); memory=$memory; cache=$cache; disk=$disk;
            gpus=$gpus; nvidiaGpus=$nvidiaGpus; errors=$errors; collectorMs=$clock.ElapsedMilliseconds;
            collectorCpuMs=($self.TotalProcessorTime.TotalMilliseconds - $cpuBefore); samplerWorkingSetBytes=$self.WorkingSet64 }
        $self.Dispose()
        [Console]::WriteLine(($row | ConvertTo-Json -Depth 5 -Compress))
        $iteration++
        if ($Samples -gt 0 -and $iteration -ge $Samples) { break }
        Start-Sleep -Milliseconds ([Math]::Max(100, $IntervalMs - $clock.ElapsedMilliseconds))
    }
} finally { if ($null -ne $owner) { $owner.Dispose() } }
