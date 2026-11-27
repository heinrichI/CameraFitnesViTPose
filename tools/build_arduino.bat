@echo off
rem Сборка и загрузка скетч exercise_led.ino через arduino-cli
rem Аргументы: build_arduino.bat [COM-порт]   (по умолчанию COM3)
setlocal
set "CLI=I:\Arduino\arduino-cli_1.5.2-rc.1_Windows_64bit\arduino-cli.exe"
set "FQBN=arduino:avr:uno"
set "PORT=%~1"
if "%PORT%"=="" set "PORT=COM3"
set "SKETCH=%~dp0..\arduino\exercise_led"

"%CLI%" compile --fqbn %FQBN% "%SKETCH%" || goto :err
"%CLI%" upload  --fqbn %FQBN% -p %PORT% "%SKETCH%" || goto :err
echo OK: скетч собран и загружен на %PORT%
exit /b 0
:err
echo ОШИБКА: сборка/загрузка не удалась
exit /b 1