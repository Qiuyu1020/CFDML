@echo off
call C:\ProgramData\anaconda3\Scripts\activate.bat ML
cd /d D:\DESKTOP\CFD_ML
streamlit run app.py
pause