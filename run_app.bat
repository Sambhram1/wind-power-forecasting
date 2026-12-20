@echo off
rem Opens the interactive forecasting app in your browser. Close this window to stop it.
cd /d "%~dp0"
"%USERPROFILE%\.venvs\wind\Scripts\python.exe" -m streamlit run app.py --server.address localhost --browser.gatherUsageStats false
