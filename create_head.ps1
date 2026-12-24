# ถ่ายรูปหลายมุมจาก webcam แล้วสร้างหัว 3D จากรูปชุดนั้น
# ใช้: .\create_head.ps1
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$bin = "$PSScriptRoot\build\release\bin"
if (-not (Test-Path "$bin\capture_photos.exe")) { throw 'ยังไม่ได้ build ให้รัน .\build.ps1 ก่อน' }

# ข้อความภายในของ LiteRT ออกทาง stderr ปนกับ error ของเรา จึงกรองเฉพาะบรรทัดของ LiteRT
function Invoke-Tool([string]$name) {
    $ErrorActionPreference = 'Continue'
    & "$bin\$name.exe" 2>&1 | ForEach-Object { "$_" } | Where-Object { $_ -notmatch '^(INFO|WARNING): ' }
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Invoke-Tool 'capture_photos'
Invoke-Tool 'build_head'
Invoke-Item "$PSScriptRoot\head\head.jpg"
