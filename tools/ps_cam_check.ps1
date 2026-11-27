$ErrorActionPreference = 'SilentlyContinue'
Write-Output '=== PnP: класс Camera ==='
Get-PnpDevice -Class Camera | Format-Table Status, FriendlyName, InstanceId -AutoSize
Write-Output '=== PnP: все устройства с "camera/webcam/video" в имени ==='
Get-CimInstance Win32_PnPEntity |
    Where-Object { $_.Name -match 'amera|ebcam|ideo|UVC' } |
    Select-Object Name, Status |
    Format-Table -AutoSize
Write-Output '=== USB-контроллеры/хабы (монитор с USB?) ==='
Get-PnpDevice | Where-Object { $_.FriendlyName -match 'onitor|USB Root|HUB' } |
    Select-Object Status, FriendlyName | Format-Table -AutoSize