#!/bin/bash
# HAAKEYE Run Script for MacOS

echo "--- Starting HAAKEYE on Mac ---"

# 1. Setup Virtual Environment
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

source venv/bin/activate

# 2. Install dependencies (Mac specific handling)
echo "Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt
pip install tensorflow-macos fastapi uvicorn opencv-python google-generativeai pynmea2 pyserial pyttsx3 speechrecognition pyaudio

# 3. Start Server in background
echo "Starting HAAKEYE Server..."
python3 server.py &
SERVER_PID=$!

# Wait for server to boot
sleep 3

# 4. Start Smart Glass App
echo "Starting HAAKEYE Smart Glass (main.py)..."
python3 main.py

# Cleanup on exit
kill $SERVER_PID
echo "HAAKEYE Stopped."
