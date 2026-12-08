@echo off
rem ==========================================================================
rem  ChesslabNNet10 - builds all three CPU versions with the net and book inside
rem
rem  Put this .bat, ChesslabNNet10.cpp, k7net.bin (the 700M / 896 net)
rem  and k7Opennings.bin together in one folder and double-click it,
rem  or run it from PowerShell:   .\build_NNet10.bat
rem  Uses MSYS2 MinGW64 g++.
rem ==========================================================================
setlocal
cd /d "%~dp0"

rem find g++: PATH first, then the usual MinGW folders
where g++ >nul 2>nul || set "PATH=D:\mingw64\bin;%PATH%"
where g++ >nul 2>nul || set "PATH=D:\msys64\mingw64\bin;%PATH%"
where g++ >nul 2>nul || set "PATH=C:\Games\Chesslab\CLCE\mingw64\bin;%PATH%"
where g++ >nul 2>nul || (
    echo g++ not found. Install MSYS2 MinGW64 g++ or add its bin folder to PATH.
    echo   ^(in the MSYS2 shell: pacman -S mingw-w64-x86_64-gcc^)
    pause
    exit /b 1
)
for /f "delims=" %%g in ('where g++') do (echo Using %%g& goto :found)
:found

set MISSING=
for %%f in (ChesslabNNet10.cpp k7net.bin k7Opennings.bin) do (
    if not exist "%%f" (
        echo   missing: %%f
        set MISSING=1
    )
)
if defined MISSING (
    echo.
    echo Every file above must be in %CD% before building.
    echo ^(Net has another name? Rename it to k7net.bin, the 700M 896 net.^)
    pause
    exit /b 1
)

echo.
echo [1/3] bmi2   (Intel Haswell+, AMD Ryzen 5000+)
g++ -O3 -march=haswell -static -pthread -Wa,-muse-unaligned-vector-move -o ChesslabNNet10_bmi2.exe ChesslabNNet10.cpp
if errorlevel 1 goto :fail

echo [2/3] avx2   (AMD Ryzen 1000-3000)
g++ -O3 -march=haswell -DNO_PEXT -static -pthread -Wa,-muse-unaligned-vector-move -o ChesslabNNet10_avx2.exe ChesslabNNet10.cpp
if errorlevel 1 goto :fail

echo [3/3] x86-64 (any 64-bit CPU)
g++ -O3 -march=x86-64 -mtune=generic -DNO_PEXT -static -pthread -o ChesslabNNet10_x86-64.exe ChesslabNNet10.cpp
if errorlevel 1 goto :fail

echo.
echo Done: ChesslabNNet10_bmi2.exe / _avx2.exe / _x86-64.exe
echo   (net and book are inside - ship only the exes)
echo   Arena options: OwnBook, BookPick Best/Weighted, BookMaxPly, BookFile,
echo   NetFile ^<embedded^>. Turn OwnBook off for engine-vs-engine testing.
echo.
echo Quick check: perft 5 must be 4865609 in all three, and bench 13 must give
echo the SAME node count in all three (424607 with the 896 net, 548829 with the 768 net):
for %%e in (bmi2 avx2 x86-64) do (
    echo --- %%e
    (echo isready& echo perft 5& echo bench 13& echo quit) | ChesslabNNet10_%%e.exe | findstr /b "perft bench info"
)
echo.
pause
exit /b 0

:fail
echo Build failed - see the messages above.
pause
exit /b 1
