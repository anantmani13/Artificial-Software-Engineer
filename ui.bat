@echo off
call "%~dp0.venv\Scripts\activate.bat"
chainlit run app.py -w
