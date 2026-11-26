@echo off
rem ---------------------------------------------------------------------------
rem  PDI Studio - inicializador para Windows.
rem
rem  Na primeira execucao cria um ambiente virtual Python e instala as
rem  dependencias (requirements.txt). Nas seguintes, apenas abre o programa.
rem
rem  O ambiente fica em %USERPROFILE%\.virtualenvs\pdi-studio, fora da pasta do
rem  projeto, para nao ser sincronizado por OneDrive/Google Drive e para nao
rem  sofrer com o limite de tamanho de caminho do Windows.
rem
rem  Uso:  run.bat                 abre o programa
rem        run.bat imagem.png      abre o programa com uma imagem
rem        run.bat --console       abre mantendo o terminal (mostra erros)
rem ---------------------------------------------------------------------------
setlocal EnableExtensions
title PDI Studio
cd /d "%~dp0"

set "VENV=%USERPROFILE%\.virtualenvs\pdi-studio"
set "PY=%VENV%\Scripts\python.exe"
set "PYW=%VENV%\Scripts\pythonw.exe"

if exist "%PY%" goto deps

echo [PDI Studio] Preparando o ambiente Python (apenas na primeira execucao)...
set "BASE="
where py >nul 2>nul
if not errorlevel 1 set "BASE=py -3"
if defined BASE goto checkversion
where python >nul 2>nul
if not errorlevel 1 set "BASE=python"
if not defined BASE goto nopython

:checkversion
%BASE% -c "import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)" >nul 2>nul
if errorlevel 1 goto nopython

%BASE% -m venv "%VENV%"
if not exist "%PY%" goto novenv

:deps
"%PY%" -c "import PySide6.QtWidgets, PySide6.QtSvg, numpy, PIL" >nul 2>nul
if not errorlevel 1 goto run

echo [PDI Studio] Instalando dependencias (PySide6, NumPy e Pillow).
echo              E preciso estar conectado a internet. Pode levar alguns minutos...
"%PY%" -m pip install --disable-pip-version-check -r "%~dp0requirements.txt"
if errorlevel 1 goto piperror

:run
if /i "%~1"=="--console" goto console
start "" "%PYW%" "%~dp0main.py" %*
goto end

:console
"%PY%" "%~dp0main.py" %2 %3 %4
goto end

:nopython
echo.
echo [ERRO] Nao foi encontrado um Python 3.9 ou mais recente.
echo        Instale em https://www.python.org/downloads/ marcando a opcao
echo        "Add python.exe to PATH" e execute este arquivo novamente.
goto fail

:novenv
echo.
echo [ERRO] Nao foi possivel criar o ambiente virtual em:
echo        %VENV%
goto fail

:piperror
echo.
echo [ERRO] A instalacao das dependencias falhou. Verifique a conexao com a
echo        internet e execute este arquivo novamente. Se o erro persistir,
echo        apague a pasta abaixo para recriar o ambiente:
echo        %VENV%
goto fail

:fail
echo.
pause
exit /b 1

:end
endlocal
