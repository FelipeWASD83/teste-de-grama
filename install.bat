@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Instalando o Teste de Grama (pyglet e numpy, uns 20 MB)...
if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv || goto error
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto error
echo.
echo Pronto. Abra pelo play.bat.
pause
exit /b 0
:error
echo.
echo A instalacao parou com erro. Veja a mensagem acima.
pause
exit /b 1
