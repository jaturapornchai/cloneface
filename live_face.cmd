@echo off
rem ดับเบิลคลิกเพื่อเปิดตัวละครของฉัน (ไฟล์นี้เป็น UTF-8 จึงต้อง chcp 65001 ก่อนถึงบรรทัดภาษาไทย)
chcp 65001 >nul
set "PROGRAM=%~dp0build\release\bin\live_face.exe"
if exist "%PROGRAM%" (
  start "" "%PROGRAM%" %*
  exit /b 0
)
powershell -NoProfile -Command "[void](New-Object -ComObject WScript.Shell).Popup('ยังไม่ได้สร้างโปรแกรม' + [char]10 + 'เปิด PowerShell ในโฟลเดอร์นี้ แล้วรัน  .\build.ps1  จากนั้นดับเบิลคลิกไฟล์นี้อีกครั้ง', 0, 'ตัวละครของฉัน', 0x1030)"
exit /b 1
