[CmdletBinding()]
param(
    [ValidateSet('CPU', 'CUDA')]
    [string]$Backend = 'CPU',
    [ValidateSet('Release', 'Debug')]
    [string]$Configuration = 'Release',
    [switch]$Benchmarks
)

$ErrorActionPreference = 'Stop'
$repoRoot = $PSScriptRoot
$logDirectory = Join-Path $repoRoot '.logs'
$buildProfile = if ($Backend -eq 'CUDA') { 'CUDA' } else { 'CPU' }
$buildDirectory = Join-Path (Join-Path $repoRoot '.builds') (Join-Path $buildProfile $Configuration)
$installDirectory = Join-Path (Join-Path $repoRoot '.dist') (Join-Path $buildProfile $Configuration)

try {
    $null = New-Item -ItemType Directory -Path $logDirectory -Force -ErrorAction Stop
    $null = New-Item -ItemType Directory -Path (Split-Path -Parent $buildDirectory) -Force -ErrorAction Stop
    $null = New-Item -ItemType Directory -Path (Split-Path -Parent $installDirectory) -Force -ErrorAction Stop
}
catch {
    [Console]::Error.WriteLine("[ERROR] Could not prepare build directories: $($_.Exception.Message)")
    exit 1
}

$started = [DateTimeOffset]::Now
$timestamp = $started.ToString('yyyy-MM-dd_HH-mm-ss')
$logName = "${timestamp}_build.log"
$logPath = Join-Path $logDirectory $logName
$suffix = 1
while (Test-Path -LiteralPath $logPath) {
    $logName = '{0}_build_{1:D2}.log' -f $timestamp, $suffix
    $logPath = Join-Path $logDirectory $logName
    $suffix++
}

$utf8 = New-Object System.Text.UTF8Encoding($false)
try {
    $script:LogWriter = New-Object System.IO.StreamWriter($logPath, $false, $utf8)
}
catch {
    [Console]::Error.WriteLine("[ERROR] Could not create build log '$logPath': $($_.Exception.Message)")
    exit 1
}
$script:LogWriter.AutoFlush = $true

function Write-BuildLog {
    param(
        [string]$Level,
        [string]$Stage,
        [string]$Message
    )

    $now = [DateTimeOffset]::Now
    $date = $now.ToString('yyyy-MM-dd')
    $time = $now.ToString('HH:mm:ss.fffzzz')
    $normalizedLevel = $Level.PadRight(5)
    $line = "[$date] [$time] [$normalizedLevel] [$Stage] $Message"
    $script:LogWriter.WriteLine($line)
    Write-Host $Message
}

function Repair-StaleCMakeCache {
    param([string[]]$Arguments, [string]$Stage)

    $buildPath = $null
    $sourcePath = $PSScriptRoot
    for ($index = 0; $index -lt ($Arguments.Count - 1); $index++) {
        if ($Arguments[$index] -ieq '-B') { $buildPath = $Arguments[$index + 1] }
        elseif ($Arguments[$index] -ieq '-S') { $sourcePath = $Arguments[$index + 1] }
    }
    if (-not $buildPath) { return }
    $buildPath = [System.IO.Path]::GetFullPath($buildPath).TrimEnd([char[]]@('\', '/'))
    $sourcePath = [System.IO.Path]::GetFullPath($sourcePath).TrimEnd([char[]]@('\', '/'))
    $projectPath = [System.IO.Path]::GetFullPath($PSScriptRoot).TrimEnd([char[]]@('\', '/'))
    if (-not $buildPath.StartsWith($projectPath + '\', [StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to repair CMake cache outside the project: $buildPath"
    }
    $cachePath = Join-Path $buildPath 'CMakeCache.txt'
    if (-not (Test-Path -LiteralPath $cachePath -PathType Leaf)) { return }
    $cache = Get-Content -LiteralPath $cachePath -ErrorAction Stop
    $sourceEntry = $cache | Where-Object { $_ -match '^CMAKE_HOME_DIRECTORY:INTERNAL=' } | Select-Object -First 1
    $buildEntry = $cache | Where-Object { $_ -match '^CMAKE_CACHEFILE_DIR:INTERNAL=' } | Select-Object -First 1
    $cachedSource = if ($sourceEntry) { $sourceEntry -replace '^CMAKE_HOME_DIRECTORY:INTERNAL=', '' } else { '' }
    $cachedBuild = if ($buildEntry) { $buildEntry -replace '^CMAKE_CACHEFILE_DIR:INTERNAL=', '' } else { '' }
    if (($cachedSource -and [System.IO.Path]::GetFullPath($cachedSource).TrimEnd([char[]]@('\', '/')) -ne $sourcePath) -or
        ($cachedBuild -and [System.IO.Path]::GetFullPath($cachedBuild).TrimEnd([char[]]@('\', '/')) -cne $buildPath)) {
        Write-BuildLog -Level 'WARN ' -Stage $Stage -Message "Stale CMake cache detected; recreating generated build directory '$buildPath'."
        Remove-Item -LiteralPath $buildPath -Recurse -Force -ErrorAction Stop
    }
}

function Invoke-LoggedCommand {
    param(
        [string]$Executable,
        [string]$Stage,
        [string[]]$Arguments
    )

    if ($Executable -eq 'cmake' -and $Arguments -contains '-B') {
        Repair-StaleCMakeCache -Arguments $Arguments -Stage $Stage
    }
    Write-BuildLog -Level 'INFO' -Stage $Stage -Message (
        $Executable + ' ' + ($Arguments -join ' ')
    )
    $previousErrorActionPreference = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & $Executable @Arguments 2>&1 | ForEach-Object {
            $line = if ($_ -is [System.Management.Automation.ErrorRecord]) {
                $_.Exception.Message
            }
            else {
                $_.ToString()
            }
            $level = 'INFO'
            if ($line -match '(?i)(fatal error|cmake error|errors while running ctest|error [A-Z]+\d+)') {
                $level = 'ERROR'
            }
            elseif ($line -match '(?i)(warning [A-Z]+\d+|cmake warning|^\s*--\s*warning:)') {
                $level = 'WARN'
            }
            Write-BuildLog -Level $level -Stage $Stage -Message $line
        }
        $commandExitCode = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $previousErrorActionPreference
    }

    if ($commandExitCode -ne 0) {
        throw "$Executable $Stage failed with exit code $commandExitCode."
    }
    Write-BuildLog -Level 'SUCCESS' -Stage $Stage -Message "Command completed successfully [exit=0]"
}

$exitCode = 0
$stage = 'configure'
Write-BuildLog -Level 'INFO ' -Stage 'build' -Message "FireRed-VAD; UTF-8; backend=$Backend; configuration=$Configuration"
Write-BuildLog -Level 'START' -Stage 'build' -Message 'Build started'

try {
    $cuda = if ($Backend -eq 'CUDA') { 'ON' } else { 'OFF' }
    $enableBenchmarks = if ($Benchmarks) { 'ON' } else { 'OFF' }
    $configureArguments = @(
        '-S', $repoRoot,
        '-B', $buildDirectory,
        "-DCMAKE_INSTALL_PREFIX=$installDirectory",
        "-DCMAKE_BUILD_TYPE=$Configuration",
        '-Dfireredvad_BUILD_EXAMPLES=ON',
        '-Dfireredvad_BUILD_WASAPI_MANUAL_TEST=OFF',
        "-Dfireredvad_BUILD_BENCHMARKS=$enableBenchmarks",
        "-Dfireredvad_USE_CUDA=$cuda",
        "-DGGML_CUDA=$cuda"
    )

    Write-BuildLog -Level 'INFO' -Stage 'build' -Message "Build directory: $buildDirectory"
    Invoke-LoggedCommand -Executable 'cmake' -Stage 'configure' -Arguments $configureArguments

    $stage = 'compile'
    Invoke-LoggedCommand -Executable 'cmake' -Stage 'compile' -Arguments @(
        '--build', $buildDirectory,
        '--config', $Configuration,
        '--parallel'
    )

    $stage = 'install'
    if (Test-Path -LiteralPath $installDirectory) {
        Remove-Item -LiteralPath $installDirectory -Recurse -Force -ErrorAction Stop
    }
    Invoke-LoggedCommand -Executable 'cmake' -Stage 'install' -Arguments @(
        '--install', $buildDirectory,
        '--config', $Configuration,
        '--prefix', $installDirectory
    )

    $stage = 'test'
    Invoke-LoggedCommand -Executable 'ctest' -Stage 'test' -Arguments @(
        '--test-dir', $buildDirectory,
        '-C', $Configuration,
        '--output-on-failure'
    )

    $stage = 'package-consumer'
    $consumerDirectory = Join-Path $repoRoot '.builds\package-consumer'
    if (Test-Path -LiteralPath $consumerDirectory) {
        Remove-Item -LiteralPath $consumerDirectory -Recurse -Force -ErrorAction Stop
    }
    $consumerPrefix = Join-Path $repoRoot '.dist'
    Invoke-LoggedCommand -Executable 'cmake' -Stage 'package-consumer' -Arguments @(
        '-S', (Join-Path $repoRoot 'tests\package-consumer'),
        '-B', $consumerDirectory,
        "-DCMAKE_PREFIX_PATH=$installDirectory"
    )
    Invoke-LoggedCommand -Executable 'cmake' -Stage 'package-consumer' -Arguments @(
        '--build', $consumerDirectory,
        '--config', $Configuration,
        '--parallel'
    )
    $consumerExecutable = Join-Path $consumerDirectory (Join-Path $Configuration 'fireredvad-package-consumer.exe')
    Invoke-LoggedCommand -Executable $consumerExecutable -Stage 'package-consumer' -Arguments @()

    $stage = 'package'
    $packageDirectory = Join-Path $repoRoot '.dist\packages'
    $null = New-Item -ItemType Directory -Path $packageDirectory -Force -ErrorAction Stop
    $cacheText = Get-Content -LiteralPath (Join-Path $buildDirectory 'CMakeCache.txt') -ErrorAction Stop
    $versionEntry = $cacheText | Where-Object { $_ -match '^CMAKE_PROJECT_VERSION:STATIC=(.+)$' } | Select-Object -First 1
    if (-not $versionEntry) {
        throw 'CMAKE_PROJECT_VERSION was not found in the build cache.'
    }
    $projectVersion = ($versionEntry -replace '^CMAKE_PROJECT_VERSION:STATIC=', '').Trim()
    $packageTimestamp = [DateTimeOffset]::Now.ToString('yyyy-MM-dd_HH-mm-ss')
    $packageName = "fireredvad-$projectVersion-$buildProfile-$Configuration-$packageTimestamp"
    Invoke-LoggedCommand -Executable 'cpack' -Stage 'package' -Arguments @(
        '--config', (Join-Path $buildDirectory 'CPackConfig.cmake'),
        '-G', 'ZIP',
        '-C', $Configuration,
        '-B', $packageDirectory,
        "-DCPACK_PACKAGE_FILE_NAME=$packageName"
    )
    $packagePath = Join-Path $packageDirectory ($packageName + '.zip')
    if (-not (Test-Path -LiteralPath $packagePath -PathType Leaf)) {
        throw "CPack package was not created: $packagePath"
    }
    $packageHash = Get-FileHash -LiteralPath $packagePath -Algorithm SHA256
    $checksumPath = Join-Path $packageDirectory ($packageName + '.sha256.txt')
    Set-Content -LiteralPath $checksumPath -Value ("$($packageHash.Hash.ToLower())  $([System.IO.Path]::GetFileName($packagePath))") -Encoding ASCII
    Write-BuildLog -Level 'SUCCESS' -Stage 'package' -Message "Release package created: $packagePath"
    Write-BuildLog -Level 'INFO ' -Stage 'package' -Message "SHA256: $($packageHash.Hash)"
}
catch {
    $exitCode = 1
    Write-BuildLog -Level 'ERROR' -Stage $stage -Message $_.Exception.Message
}
finally {
    $duration = [DateTimeOffset]::Now - $started
    $result = if ($exitCode -eq 0) { 'SUCCESS' } else { 'FAILED' }
    $elapsed = '{0:00}:{1:00}:{2:00}' -f [math]::Floor($duration.TotalHours), $duration.Minutes, $duration.Seconds
    Write-BuildLog -Level $result -Stage 'build' -Message "Build finished [Duration: $elapsed] [exit=$exitCode]"
    $script:LogWriter.Dispose()
}

Write-Host "[INFO] Build log saved to: $logPath"
exit $exitCode
