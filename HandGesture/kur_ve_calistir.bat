@echo off
echo Gerekli kutuphane kontrol ediliyor...
python -m pip install --upgrade pip
pip install opencv-python mediapipe numpy
echo.
echo Kurulum tamamlandi! Uygulama baslatiliyor...
python hand_gesture_art.py
pause
