# ดาวน์โหลดไฟล์ที่ขาด, build และรันทดสอบ
# ใช้: .\build.ps1
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$root = $PSScriptRoot

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -latest -property installationPath
if (-not $vs) { throw 'ไม่พบ Visual Studio Build Tools (C++)' }

# เข้า developer shell แบบ x64 เพื่อให้มี cl, cmake และ ninja
Import-Module "$vs\Common7\Tools\Microsoft.VisualStudio.DevShell.dll"
Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64' | Out-Null

function Invoke-Step([string]$name, [scriptblock]$command) {
    & $command
    if ($LASTEXITCODE -ne 0) { throw "$name ไม่สำเร็จ (exit $LASTEXITCODE)" }
}

$vcpkgTag = '2026.10.16'
$vcpkg = "$root\third_party\vcpkg"
if (-not (Test-Path "$vcpkg\vcpkg.exe")) {
    if (-not (Test-Path "$vcpkg\.git")) {
        Invoke-Step 'ดึง vcpkg' { git clone --quiet --branch $vcpkgTag https://github.com/microsoft/vcpkg.git $vcpkg }
    }
    Invoke-Step 'ติดตั้ง vcpkg' { & "$vcpkg\bootstrap-vcpkg.bat" -disableMetrics }
}
New-Item -ItemType Directory -Force "$root\third_party\vcpkg_cache", "$root\third_party\vcpkg_downloads" | Out-Null

Push-Location $root
try {
    Invoke-Step 'ดาวน์โหลดโมเดล' { cmake -P cmake/fetch_deps.cmake }
    Invoke-Step 'configure' { cmake --preset release }
    Invoke-Step 'build' { cmake --build --preset release }
    Invoke-Step 'ทดสอบ' { ctest --preset release }
} finally {
    Pop-Location
}
