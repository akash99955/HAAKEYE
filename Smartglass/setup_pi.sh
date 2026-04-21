#!/bin/bash
# HAAKEYE Smart Glass Setup Script for Raspberry Pi 5

echo "--- Starting HAAKEYE Setup ---"

# 1. Update system
sudo apt update && sudo apt install -y python3-venv libcamera-apps-lite v4l-utils espeak-ng libespeak-dev

# 2. Create and activate virtual environment
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python -m venv venv
fi

source venv/bin/activate

# 3. Install dependencies
echo "Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

# 4. Success message
echo "--- Setup Complete ---"
echo "IMPORTANT: For NEO-M8L GPS, ensure Serial/UART is enabled in raspi-config."
echo "To run the app on Pi 5: libcamerify python main.py"
echo "To run the app on Pi 4: python main.py"
