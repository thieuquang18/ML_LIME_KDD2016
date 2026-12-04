@echo off
setlocal
cd /d "%~dp0.."



where ffmpeg >nul 2>&1
if errorlevel 1 (
    echo ERROR: FFmpeg not found in PATH.
    exit /b 1
)

where ffprobe >nul 2>&1
if errorlevel 1 (
    echo ERROR: FFprobe not found in PATH.
    exit /b 1
)

py -3.13 -c "import manim"
if errorlevel 1 (
    echo ERROR: Manim is missing.
    exit /b 1
)

echo [1/2] Rendering Manim at 1080p...
py -3.13 -m manim -qh --resolution 1920,1080 --fps 30 --media_dir Manim\media Manim\lime_video.py LIMEExplained
if errorlevel 1 goto failed

echo [2/2] Combining existing local narration and subtitles...
py -3.13 -X utf8 build_final_video.py
if errorlevel 1 goto failed

echo SUCCESS: Video\Manim_Final.mp4
exit /b 0

:failed
echo ERROR: Video build failed.
exit /b 1


