param(
    [int]$Segments = 8,
    [int]$MaxParallel = 16,
    [string]$Destination = "data/large_temporal"
)

$ErrorActionPreference = "Stop"
if ($Segments -lt 1 -or $Segments -gt 512) {
    throw "Segments must be between 1 and 512"
}
if ($MaxParallel -lt 1 -or $MaxParallel -gt 32) {
    throw "MaxParallel must be between 1 and 32"
}

$root = (Resolve-Path -LiteralPath ".").Path
$destinationPath = [IO.Path]::GetFullPath((Join-Path $root $Destination))
if (-not $destinationPath.StartsWith($root + [IO.Path]::DirectorySeparatorChar)) {
    throw "Destination must stay inside the project: $destinationPath"
}
New-Item -ItemType Directory -Force -Path $destinationPath | Out-Null

$files = @(
    @{
        Name = "wiki-talk-temporal.txt.gz"
        Url = "https://snap.stanford.edu/data/wiki-talk-temporal.txt.gz"
        Bytes = [int64]48120144
    },
    @{
        Name = "sx-stackoverflow-a2q.txt.gz"
        Url = "https://snap.stanford.edu/data/sx-stackoverflow-a2q.txt.gz"
        Bytes = [int64]164703302
    }
)

foreach ($spec in $files) {
    $final = Join-Path $destinationPath $spec.Name
    if ((Test-Path -LiteralPath $final) -and
        (Get-Item -LiteralPath $final).Length -eq $spec.Bytes) {
        Write-Host "Already complete: $($spec.Name)"
        continue
    }

    $chunkRoot = Join-Path $destinationPath (".chunks_" + $spec.Name)
    New-Item -ItemType Directory -Force -Path $chunkRoot | Out-Null
    $chunkSize = [int64][Math]::Ceiling($spec.Bytes / [double]$Segments)
    $pending = @()
    for ($index = 0; $index -lt $Segments; $index++) {
        $start = [int64]$index * $chunkSize
        $end = [Math]::Min($spec.Bytes - 1, $start + $chunkSize - 1)
        if ($start -gt $end) { continue }
        $chunk = Join-Path $chunkRoot ("{0:D3}.part" -f $index)
        $expected = $end - $start + 1
        if ((Test-Path -LiteralPath $chunk) -and
            (Get-Item -LiteralPath $chunk).Length -eq $expected) {
            Write-Host "Reusing $($spec.Name) chunk $index"
            continue
        }
        $pending += ,@($spec.Url, $start, $end, $chunk, $expected)
    }
    if ($pending.Count) {
        Write-Host "Downloading $($spec.Name): $($pending.Count) ranges, up to $MaxParallel parallel"
        for ($offset = 0; $offset -lt $pending.Count; $offset += $MaxParallel) {
            $last = [Math]::Min($pending.Count - 1, $offset + $MaxParallel - 1)
            $jobs = @()
            foreach ($request in $pending[$offset..$last]) {
                $jobs += Start-Job -ScriptBlock {
                    param($Url, $Start, $End, $Chunk, $Expected)
                    & curl.exe -L --silent --show-error --fail --retry 5 `
                        --connect-timeout 30 --max-time 180 `
                        --range "$Start-$End" -o $Chunk $Url
                    if ($LASTEXITCODE -ne 0) { throw "curl exit code $LASTEXITCODE" }
                    $actual = (Get-Item -LiteralPath $Chunk).Length
                    if ($actual -ne $Expected) {
                        throw "Chunk length mismatch: $actual != $Expected"
                    }
                } -ArgumentList $request[0], $request[1], $request[2], $request[3], $request[4]
            }
            $jobs | Wait-Job | Receive-Job
            $failed = @($jobs | Where-Object State -ne "Completed")
            $jobs | Remove-Job -Force
            if ($failed.Count) { throw "One or more ranges failed for $($spec.Name)" }
            Write-Host "Completed ranges $offset-$last of $($pending.Count - 1)"
        }
    }

    $assembling = $final + ".assembling"
    $output = [IO.File]::Open($assembling, [IO.FileMode]::Create,
                             [IO.FileAccess]::Write, [IO.FileShare]::None)
    try {
        for ($index = 0; $index -lt $Segments; $index++) {
            $chunk = Join-Path $chunkRoot ("{0:D3}.part" -f $index)
            if (-not (Test-Path -LiteralPath $chunk)) { continue }
            $input = [IO.File]::OpenRead($chunk)
            try { $input.CopyTo($output) } finally { $input.Dispose() }
        }
    } finally {
        $output.Dispose()
    }
    $assembledBytes = (Get-Item -LiteralPath $assembling).Length
    if ($assembledBytes -ne $spec.Bytes) {
        throw "Assembled length mismatch for $($spec.Name): $assembledBytes != $($spec.Bytes)"
    }
    Move-Item -LiteralPath $assembling -Destination $final -Force
    Remove-Item -LiteralPath $chunkRoot -Recurse -Force
    Write-Host "Completed: $($spec.Name) ($assembledBytes bytes)"
}

Get-ChildItem -LiteralPath $destinationPath -Filter "*.gz" | Sort-Object Name |
    Select-Object Name, Length, @{Name="SHA256";Expression={(Get-FileHash $_.FullName -Algorithm SHA256).Hash}}
