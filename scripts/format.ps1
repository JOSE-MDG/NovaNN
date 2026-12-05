#!/usr/bin/env pwsh
# Format C/C++ and Python sources with clang-format and/or ruff.
# Mirrors the conventions of scripts/build-presets.ps1 and scripts/compile-presets.ps1.

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$ScriptDir = $PSScriptRoot
$ScriptName = Split-Path -Leaf $PSCommandPath

Import-Module (Join-Path $ScriptDir 'lib/common.psm1') -Force
$ProjectRoot = Initialize-ScriptContext

$Colors = Get-ScriptColors
$IsTTY = [bool]$Colors.IsTTY
$C_RESET = $Colors.Reset
$C_BOLD = $Colors.Bold
$C_DIM = $Colors.Dim
$C_RED = $Colors.Red
$C_GREEN = $Colors.Green
$C_YELLOW = $Colors.Yellow
$C_CYAN = $Colors.Cyan
$C_CLEAR = $Colors.Clear

# -----------------------------------------------------------------------------
# Defaults
# -----------------------------------------------------------------------------
$FormatterMode = 'auto'          # auto | clang-format | ruff
$Types = @()
$AllCCxxH = $false
$AllPython = $false
$Check = $false
$ClangFormatBin = 'clang-format'
$RuffBin = 'ruff'
$ExcludeDirs = @('build', 'thirdParty', '.git', '.venv')
$Verbose = $false
$Directory = '.'
$NeedsFormat = $false

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

function Write-DieLocal {
    param([Parameter(Mandatory)][string]$Message)
    [Console]::Error.WriteLine("$($C_RED)ERROR:$($C_RESET) $Message")
    exit 1
}

function Have-Binary {
    param([Parameter(Mandatory)][string]$Bin)
    return [bool](Get-Command -Name $Bin -ErrorAction SilentlyContinue)
}

function Collect-Files {
    param(
        [Parameter(Mandatory)][string]$Type,
        [Parameter(Mandatory)][string]$Dir
    )

    switch ($Type) {
        'c' {
            Get-ChildItem -Path $Dir -Recurse -File -Filter '*.c' |
                ForEach-Object { $_.FullName }
        }
        'cxx' {
            Get-ChildItem -Path $Dir -Recurse -File |
                Where-Object { $_.Extension -in @('.cpp', '.cc', '.cxx', '.cu', '.hip') } |
                ForEach-Object { $_.FullName }
        }
        'h' {
            Get-ChildItem -Path $Dir -Recurse -File |
                Where-Object { $_.Extension -in @('.h', '.hh', '.hpp', '.hxx', '.cuh', '.hiph') } |
                ForEach-Object { $_.FullName }
        }
        'py' {
            Get-ChildItem -Path $Dir -Recurse -File -Filter '*.py' |
                ForEach-Object { $_.FullName }
        }
        default {
            Write-DieLocal "unknown file type: $Type"
        }
    } | Where-Object {
        $path = $_
        # FullName uses backslashes on Windows. Normalize before matching.
        $normalized = $path -replace '\\', '/'
        $keep = $true
        foreach ($e in $ExcludeDirs) {
            if ($normalized -like "*/$e/*") { $keep = $false; break }
        }
        $keep
    }
}

function Parse-Types {
    param([Parameter(Mandatory)][string]$Raw)

    $parts = $Raw -split ','
    foreach ($t in $parts) {
        $t = $t.Trim()
        if (-not $t) { continue }
        switch ($t) {
            'c' { $script:Types += 'c' }
            'cxx' { $script:Types += 'cxx' }
            'h' { $script:Types += 'h' }
            'py' { $script:Types += 'py' }
            default { Write-UsageErrorAndExit "invalid --type '$t' (expected c, cxx, h or py)" }
        }
    }
}

function Show-Usage {
    @"
$($C_BOLD)Usage:$($C_RESET) $ScriptName [OPTIONS] [DIRECTORY]

Format C/C++ and/or Python source files with clang-format and/or ruff.

$($C_BOLD)Arguments:$($C_RESET)
  DIRECTORY         Directory to scan recursively (default: .)

$($C_BOLD)Options:$($C_RESET)
  -t, --type TYPE           File types to format: c, cxx, h, py.
                            Repeatable or comma-separated (e.g. -t c,cxx,h).
  --all-c-cxx-h-sources     Shortcut for --type c --type cxx --type h.
  --all-python-sources      Shortcut for --type py.
  -f, --formatter FMT       Single formatter: clang-format, ruff or auto.
                            Default: auto (detect by extension).
  --check                   Only verify; do not modify files.
  --clang-format-bin PATH   Path to the clang-format binary.
  --ruff-bin PATH           Path to the ruff binary.
  --exclude DIR             Directory to exclude (repeatable).
                            Default: build thirdParty .git .venv.
  -v, --verbose             Print per-file details.
  -h, --help                Show this help and exit.

$($C_BOLD)Examples:$($C_RESET)
  $ScriptName                                        Format everything under . (auto-detect).
  $ScriptName --type c,cxx,h ./ncore                 Format C/C++ sources under ./ncore.
  $ScriptName --all-c-cxx-h-sources ./ncore/include  Same as above.
  $ScriptName --formatter ruff --type py ./nova      Format Python with ruff.
  $ScriptName --all-c-cxx-h-sources --check          CI: fail if any file needs formatting.

$($C_BOLD)Exit status:$($C_RESET)
  0  all formatted (or nothing to do)
  1  execution failure
  2  usage error
  3  (--check) at least one file needs re-formatting
"@ | Write-Host
}

# -----------------------------------------------------------------------------
# Argument parsing
# -----------------------------------------------------------------------------

for ($i = 0; $i -lt $args.Count; $i++) {
    $arg = $args[$i]

    if ($arg -in '-h', '--help') {
        Show-Usage
        exit 0
    }
    elseif ($arg -in '-t', '--type') {
        if ($i + 1 -ge $args.Count) { Write-UsageErrorAndExit "option '$arg' requires a value" }
        $i++
        Parse-Types -Raw $args[$i]
    }
    elseif ($arg -eq '--all-c-cxx-h-sources') {
        $AllCCxxH = $true
    }
    elseif ($arg -eq '--all-python-sources') {
        $AllPython = $true
    }
    elseif ($arg -in '-f', '--formatter') {
        if ($i + 1 -ge $args.Count) { Write-UsageErrorAndExit "option '$arg' requires a value" }
        $i++
        $fmt = $args[$i]
        if ($fmt -in 'clang-format', 'ruff', 'auto') {
            $FormatterMode = $fmt
        }
        else {
            Write-UsageErrorAndExit "invalid --formatter '$fmt' (expected clang-format, ruff or auto)"
        }
    }
    elseif ($arg -eq '--check') {
        $Check = $true
    }
    elseif ($arg -eq '--clang-format-bin') {
        if ($i + 1 -ge $args.Count) { Write-UsageErrorAndExit "option '$arg' requires a value" }
        $i++
        $ClangFormatBin = $args[$i]
    }
    elseif ($arg -eq '--ruff-bin') {
        if ($i + 1 -ge $args.Count) { Write-UsageErrorAndExit "option '$arg' requires a value" }
        $i++
        $RuffBin = $args[$i]
    }
    elseif ($arg -eq '--exclude') {
        if ($i + 1 -ge $args.Count) { Write-UsageErrorAndExit "option '$arg' requires a value" }
        $i++
        $ExcludeDirs += $args[$i]
    }
    elseif ($arg -in '-v', '--verbose') {
        $Verbose = $true
    }
    elseif ($arg.StartsWith('-')) {
        Write-UsageErrorAndExit "unknown option: $arg"
    }
    else {
        if ($Directory -ne '.') { Write-UsageErrorAndExit 'only one DIRECTORY is allowed' }
        $Directory = $arg
    }
}

# -----------------------------------------------------------------------------
# Validation
# -----------------------------------------------------------------------------

# Resolve types.
if ($AllCCxxH) { $Types += @('c', 'cxx', 'h') }
if ($AllPython) { $Types += 'py' }

# Deduplicate while preserving order.
if ($Types.Count -gt 0) {
    $Types = @($Types | Select-Object -Unique)
}

if ($Types.Count -eq 0) {
    $Types = @('c', 'cxx', 'h', 'py')
}

if (-not (Test-Path -LiteralPath $Directory -PathType Container)) {
    Write-DieLocal "directory not found: $Directory"
}

# -----------------------------------------------------------------------------
# Collect files per type
# -----------------------------------------------------------------------------

$CFiles = @()
$RFiles = @()

foreach ($t in $Types) {
    $files = @(Collect-Files -Type $t -Dir $Directory)
    switch ($t) {
        'c' { $CFiles += $files }
        'cxx' { $CFiles += $files }
        'h' { $CFiles += $files }
        'py' { $RFiles += $files }
    }
}

# Sort for deterministic output. Guard against empty arrays.
if ($CFiles.Count -gt 0) {
    $CFileList = @($CFiles | Sort-Object -Unique)
}
else {
    $CFileList = @()
}
if ($RFiles.Count -gt 0) {
    $RFileList = @($RFiles | Sort-Object -Unique)
}
else {
    $RFileList = @()
}

$TotalFiles = $CFileList.Count + $RFileList.Count

if ($TotalFiles -eq 0) {
    Write-Host "$($C_YELLOW)No files to format under $Directory$($C_RESET)"
    exit 0
}

# -----------------------------------------------------------------------------
# Verify binaries
# -----------------------------------------------------------------------------

switch ($FormatterMode) {
    'clang-format' {
        if (-not (Have-Binary -Bin $ClangFormatBin)) {
            Write-DieLocal "clang-format not found: $ClangFormatBin (install it or pass --clang-format-bin)"
        }
    }
    'ruff' {
        if (-not (Have-Binary -Bin $RuffBin)) {
            Write-DieLocal "ruff not found: $RuffBin (install it or pass --ruff-bin)"
        }
    }
    'auto' {
        if ($CFileList.Count -gt 0 -and -not (Have-Binary -Bin $ClangFormatBin)) {
            Write-DieLocal "clang-format not found: $ClangFormatBin (install it or pass --clang-format-bin)"
        }
        if ($RFileList.Count -gt 0 -and -not (Have-Binary -Bin $RuffBin)) {
            Write-DieLocal "ruff not found: $RuffBin (install it or pass --ruff-bin)"
        }
    }
}

# -----------------------------------------------------------------------------
# Format / check. Helpers return 0 for success, 1 for "needs formatting" in
# check mode, and 2 for an execution failure. Exit 2 is reserved for usage
# errors by scripts/lib/common.psm1.
# -----------------------------------------------------------------------------

function Run-ClangFormatWrite {
    if ($CFileList.Count -eq 0) { return $true }
    if ($Verbose) {
        Write-Host "$($C_DIM)  clang-format -i ($($CFileList.Count) files)$($C_RESET)"
    }
    $tmp = [System.IO.Path]::GetTempFileName()
    try {
        # WriteAllLines emits UTF-8 without a BOM; -Encoding UTF8 adds one on
        # Windows PowerShell 5.1 and clang-format would see a broken path.
        [System.IO.File]::WriteAllLines($tmp, [string[]]$CFileList)
        Invoke-Native -FilePath $ClangFormatBin -ArgumentList @('-i', "--files=$tmp") | Out-Null
        return $true
    }
    catch {
        return $false
    }
    finally {
        Remove-Item -LiteralPath $tmp -ErrorAction SilentlyContinue
    }
}

function Run-ClangFormatCheck {
    if ($CFileList.Count -eq 0) { return 0 }
    $tmp = [System.IO.Path]::GetTempFileName()
    $errFile = [System.IO.Path]::GetTempFileName()
    try {
        # WriteAllLines emits UTF-8 without a BOM; -Encoding UTF8 adds one on
        # Windows PowerShell 5.1 and clang-format would see a broken path.
        [System.IO.File]::WriteAllLines($tmp, [string[]]$CFileList)
        & $ClangFormatBin --dry-run --Werror "--files=$tmp" 2> $errFile | Out-Null
        $rc = $LASTEXITCODE
        if ($rc -eq 0) { return 0 }
        if ($rc -eq 1) {
            # A broken formatter can also exit 1. Only clang-format's own
            # violation diagnostic proves the exit means "needs formatting".
            $diagnostics = Get-Content -LiteralPath $errFile -Raw
            if ($diagnostics -notmatch 'clang-format-violations') {
                Write-Host "$($C_RED)ERROR:$($C_RESET) clang-format failed with exit code $rc"
                return 2
            }
            $script:NeedsFormat = $true
            if ($Verbose) {
                $seen = @{}
                Get-Content -LiteralPath $errFile |
                    Where-Object { $_ -match 'error: code should be clang-formatted' } |
                    ForEach-Object {
                        $name = ($_ -split ':')[0]
                        if (-not $seen.ContainsKey($name)) {
                            $seen[$name] = $true
                            Write-Host "  $($C_YELLOW)⚠ needs formatting:$($C_RESET) $name"
                        }
                    }
            }
            return 1
        }
        Write-Host "$($C_RED)ERROR:$($C_RESET) clang-format failed with exit code $rc"
        return 2
    }
    catch {
        Write-Host "$($C_RED)ERROR:$($C_RESET) clang-format failed: $($_.Exception.Message)"
        return 2
    }
    finally {
        Remove-Item -LiteralPath $tmp, $errFile -ErrorAction SilentlyContinue
    }
}

function Run-RuffWrite {
    if ($RFileList.Count -eq 0) { return $true }
    if ($Verbose) {
        Write-Host "$($C_DIM)  ruff format ($($RFileList.Count) files)$($C_RESET)"
    }
    try {
        Invoke-Native -FilePath $RuffBin -ArgumentList (@('format') + $RFileList) | Out-Null
        return $true
    }
    catch {
        return $false
    }
}

function Run-RuffCheck {
    if ($RFileList.Count -eq 0) { return 0 }
    try {
        # Ruff writes the "would be reformatted" diagnostics to stdout.
        $out = & $RuffBin format --check @RFileList 2>$null | Out-String
        $rc = $LASTEXITCODE
        if ($rc -eq 0) { return 0 }
        if ($out -match 'would be reformatted') {
            $script:NeedsFormat = $true
            if ($Verbose) {
                $out -split '\r?\n' |
                    Where-Object { $_ -match 'unformatted|would be reformatted' } |
                    ForEach-Object { Write-Host "  $($C_DIM)$_$($C_RESET)" }
            }
            return 1
        }
        Write-Host "$($C_RED)ERROR:$($C_RESET) ruff format --check failed with exit code $rc"
        return 2
    }
    catch {
        Write-Host "$($C_RED)ERROR:$($C_RESET) ruff format --check failed: $($_.Exception.Message)"
        return 2
    }
}

if ($Check) {
    Write-Host "$($C_BOLD)NovaNN — format check$($C_RESET)"
    Write-Host "$($C_DIM)$TotalFiles file(s) under $Directory$($C_RESET)"

    if ($CFileList.Count -gt 0) {
        $rc = Run-ClangFormatCheck
        if ($rc -eq 2) { exit 1 }
    }
    if ($RFileList.Count -gt 0) {
        $rc = Run-RuffCheck
        if ($rc -eq 2) { exit 1 }
    }

    if ($NeedsFormat) {
        Write-Host "$($C_RED)✘ one or more files need re-formatting$($C_RESET)"
        exit 3
    }
    Write-Host "$($C_GREEN)✔ All $TotalFiles file(s) are properly formatted.$($C_RESET)"
    exit 0
}

# Write mode
Write-Host "$($C_BOLD)NovaNN — format$($C_RESET)"
Write-Host "$($C_DIM)$TotalFiles file(s) under $Directory$($C_RESET)"

$Failed = $false
if ($CFileList.Count -gt 0) {
    if (-not (Run-ClangFormatWrite)) { $Failed = $true }
}
if ($RFileList.Count -gt 0) {
    if (-not (Run-RuffWrite)) { $Failed = $true }
}

if ($Failed) {
    Write-Host "$($C_RED)✘ formatting failed$($C_RESET)"
    exit 1
}

Write-Host "$($C_GREEN)✔ All $TotalFiles file(s) formatted successfully.$($C_RESET)"
exit 0
