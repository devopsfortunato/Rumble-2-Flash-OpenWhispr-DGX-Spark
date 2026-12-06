#!/usr/bin/env pwsh
<#
.SYNOPSIS
    Clones/updates OpenWhispr/openwhispr (main), applies the self-hosted meeting
    patches from patches/openwhispr/*.patch, installs dependencies, runs unit
    tests + typecheck + renderer build, and optionally packages the desktop app.
#>
[CmdletBinding()]
param(
    [string]$WorkDir = (Join-Path (Split-Path -Parent $PSScriptRoot) ".build\openwhispr-src"),
    [string]$RepoUrl = "https://github.com/OpenWhispr/openwhispr.git",
    [string]$UpstreamRef = "main",
    [string]$Branch = "feat/self-hosted-meetings",
    [switch]$SkipTests,
    [switch]$Package
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$PatchDir = Join-Path $RepoRoot "patches\openwhispr"

$Patches = @(Get-ChildItem -Path $PatchDir -Filter "*.patch" | Sort-Object Name)
if ($Patches.Count -eq 0) {
    throw "No patch files found in $PatchDir"
}

Write-Host "==> Preparing OpenWhispr source in $WorkDir"
if (-not (Test-Path (Join-Path $WorkDir ".git"))) {
    New-Item -ItemType Directory -Path (Split-Path -Parent $WorkDir) -Force | Out-Null
    git clone $RepoUrl $WorkDir
    if ($LASTEXITCODE -ne 0) { throw "git clone failed" }
} else {
    git -C $WorkDir fetch origin $UpstreamRef
    if ($LASTEXITCODE -ne 0) { throw "git fetch failed" }
}

git -C $WorkDir checkout -B $Branch "origin/$UpstreamRef"
if ($LASTEXITCODE -ne 0) { throw "git checkout failed" }

$UpstreamSha = (git -C $WorkDir rev-parse HEAD).Trim()
Write-Host "==> Applying $($Patches.Count) patch(es) onto upstream $UpstreamRef ($UpstreamSha)"
foreach ($Patch in $Patches) {
    Write-Host "    Applying $($Patch.Name)"
    git -C $WorkDir am --3way $Patch.FullName
    if ($LASTEXITCODE -ne 0) {
        git -C $WorkDir am --abort 2>$null
        throw "Failed to apply patch $($Patch.Name)"
    }
}

Push-Location $WorkDir
try {
    $NpmArgs = @("--engine-strict=false")
    if (-not $Package) {
        Write-Host "==> Installing dependencies (npm ci --ignore-scripts)"
        npm ci --ignore-scripts @NpmArgs
        if ($LASTEXITCODE -ne 0) { throw "npm ci failed" }
        npm run apply:patches @NpmArgs
        if ($LASTEXITCODE -ne 0) { throw "apply:patches failed" }
    } else {
        Write-Host "==> Installing full dependencies for packaging (npm ci)"
        npm ci @NpmArgs
        if ($LASTEXITCODE -ne 0) { throw "npm ci failed" }
    }

    if (-not $SkipTests) {
        Write-Host "==> Running self-hosted & meeting unit tests"
        node --import tsx --test `
            test/helpers/meetingTranscriptionRouting.test.js `
            test/helpers/meetingStreamingProviders.test.js `
            test/helpers/selfHostedSttHeaders.test.js `
            test/helpers/selfHostedMeetingTranscription.test.js `
            test/helpers/productPolicy.test.js
        if ($LASTEXITCODE -ne 0) { throw "Unit tests failed" }
    }

    Write-Host "==> Running TypeScript typecheck"
    npm run typecheck @NpmArgs
    if ($LASTEXITCODE -ne 0) { throw "typecheck failed" }

    Write-Host "==> Building renderer bundle"
    npm run build:renderer @NpmArgs
    if ($LASTEXITCODE -ne 0) { throw "build:renderer failed" }

    if ($Package) {
        Write-Host "==> Packaging Windows desktop app (npm run pack)"
        npm run pack @NpmArgs
        if ($LASTEXITCODE -ne 0) { throw "npm run pack failed" }
    }
} finally {
    Pop-Location
}

Write-Host "==> Done. Patched OpenWhispr workspace: $WorkDir"
