# Native Windows x64 installer. The release workflow fills in the repository and version.
& {
    $ErrorActionPreference = 'Stop'
    if ($env:OS -ne 'Windows_NT' -or $env:PROCESSOR_ARCHITECTURE -ne 'AMD64') {
        throw 'Run this installer in x64 PowerShell on Windows.'
    }

    $version = '__VERSION__'
    $base = "https://github.com/__REPO__/releases/download/v$version"
    $platform = $env:CANDLE_VLLM_PLATFORM
    if (!$platform) {
        if (!(Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue)) {
            throw 'Install the NVIDIA driver or set CANDLE_VLLM_PLATFORM explicitly.'
        }
        $cap = & nvidia-smi.exe --id=0 --query-gpu=compute_cap --format=csv,noheader,nounits
        if ($LASTEXITCODE -ne 0 -or "$cap".Trim() -notmatch '^(\d+)\.(\d)$') {
            throw 'Cannot read the compute capability of GPU 0. Check nvidia-smi or set CANDLE_VLLM_PLATFORM.'
        }
        $platform = "sm$($Matches[1])$($Matches[2])"
    }
    if ($platform -notin 'sm75', 'sm86', 'sm89', 'sm120') {
        throw "Unsupported target $platform. Set CANDLE_VLLM_PLATFORM to sm75, sm86, sm89 or sm120."
    }

    $asset = "candle-vllm-$version-windows-x64-$($platform.ToLowerInvariant()).zip"
    $root = Join-Path $env:LOCALAPPDATA 'candle-vllm'
    $bin = Join-Path $root 'bin'
    $stage = Join-Path $root ([guid]::NewGuid().ToString())
    $archive = Join-Path $stage $asset
    $new = Join-Path $stage 'new'
    $old = Join-Path $stage 'old'
    New-Item -ItemType Directory -Path $stage -Force | Out-Null
    $client = New-Object System.Net.WebClient
    try {
        Write-Host "Downloading $asset"
        $sums = $client.DownloadString("$base/SHA256SUMS")
        $pattern = '(?m)^([0-9a-f]{64})  \./' + [regex]::Escape($asset) + '\r?$'
        if ($sums -notmatch $pattern) { throw "Missing checksum for $asset" }
        $expected = $Matches[1]
        $client.DownloadFile("$base/$asset", $archive)
        if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne $expected) {
            throw "SHA256 mismatch for $asset"
        }

        Expand-Archive -LiteralPath $archive -DestinationPath $new
        & (Join-Path $new 'candle-vllm.exe') --version
        if ($LASTEXITCODE -ne 0) {
            throw 'Cannot launch candle-vllm. Check the x64 Visual C++ Redistributable.'
        }
        if (Test-Path -LiteralPath $bin) {
            $marker = Join-Path $bin 'build.txt'
            if (!(Test-Path -LiteralPath $marker -PathType Leaf) -or
                (Get-Content -LiteralPath $marker -TotalCount 1) -notlike 'candle-vllm *') {
                throw "Refusing to replace an unrecognized directory at $bin"
            }
            Move-Item -LiteralPath $bin -Destination $old
        }
        Move-Item -LiteralPath $new -Destination $bin
    } finally {
        $client.Dispose()
        if ((Test-Path -LiteralPath $old) -and !(Test-Path -LiteralPath $bin)) {
            Move-Item -LiteralPath $old -Destination $bin
        }
        Remove-Item -LiteralPath $stage -Recurse -Force
    }

    $userPath = [Environment]::GetEnvironmentVariable('Path', 'User')
    if ($bin -notin ($userPath -split ';')) {
        [Environment]::SetEnvironmentVariable('Path', ("$userPath;$bin").TrimStart(';'), 'User')
    }
    if ($bin -notin ($env:Path -split ';')) { $env:Path = "$bin;$env:Path" }
    Write-Host "Installed in $bin. Run candle-vllm --help to get started."
}
