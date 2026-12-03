@echo off
rem ---------------------------------------------------------------------------
rem  PDI Studio - roda todos os testes automatizados.
rem
rem  Usa o mesmo ambiente do run.bat (que precisa ter sido executado uma vez)
rem  e instala o pytest nele na primeira execucao.
rem
rem  Uso:  testes.bat              todos os testes
rem        testes.bat -v           mostra o nome de cada caso
rem ---------------------------------------------------------------------------
setlocal EnableExtensions
title PDI Studio - testes
cd /d "%~dp0"

set "PY=%USERPROFILE%\.virtualenvs\pdi-studio\Scripts\python.exe"
if exist "%PY%" goto pytest
echo [ERRO] Ambiente nao encontrado. Execute o run.bat uma vez antes dos testes.
goto fail

:pytest
"%PY%" -c "import pytest" >nul 2>nul
if not errorlevel 1 goto run
echo [PDI Studio] Instalando o pytest no ambiente (apenas na primeira vez)...
"%PY%" -m pip install --disable-pip-version-check pytest
if errorlevel 1 goto fail

:run
"%PY%" -m pytest -p no:cacheprovider %*
if errorlevel 1 goto failtests
echo.
echo [OK] Todos os testes passaram.
goto end

:failtests
echo.
echo [ATENCAO] Algum teste falhou. Veja as mensagens acima.
goto fail

:fail
echo.
pause
exit /b 1

:end
echo.
pause
endlocal
