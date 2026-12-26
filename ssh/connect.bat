@echo off
title SSH to <HOSTNAME> (<USER>)
echo Connecting to <HOST_IP> ...
echo Password = that machine's Windows login password
echo.
ssh <USER>@<HOST_IP>
echo.
echo --- disconnected ---
pause
