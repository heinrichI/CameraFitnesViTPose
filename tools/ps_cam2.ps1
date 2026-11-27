$ErrorActionPreference='SilentlyContinue'
Write-Output '=== PnP class Camera ==='
Get-PnpDevice -Class Camera | Format-Table Status, FriendlyName, InstanceId -AutoSize
Write-Output '=== camera-like devices ==='
Get-CimInstance Win32_PnPEntity | Where-Object { $_.Name -match 'amera|ebcam|ideo|UVC|C9' } | Select-Object Name, Status | Format-Table -AutoSize
