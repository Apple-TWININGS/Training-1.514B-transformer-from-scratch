@echo off
rem Scheduled local power-off after the overnight shift (2026-12-31 ~03:00 local).
rem Written by the agent at the user's explicit request; 25-minute delay so the
rem final handoff message can be delivered first.
shutdown /s /f /t 1500
