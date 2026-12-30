@echo off
cd /d "%~dp0"
echo Starting Car Price Estimator at http://127.0.0.1:5000
echo Open http://127.0.0.1:5000/predict in your browser.
".\.venv\Scripts\python.exe" -m waitress --host=127.0.0.1 --port=5000 app:app
pause
