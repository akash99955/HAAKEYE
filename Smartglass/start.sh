#!/bin/bash
cd /home/akash/Desktop/Smartglass || exit 1

sleep 15

source /home/akash/Desktop/Smartglass/.venv/bin/activate

export DISPLAY=:0
export XDG_RUNTIME_DIR=/run/user/1000

exec /home/akash/Desktop/Smartglass/.venv/bin/python /home/akash/Desktop/Smartglass/main.py >> /home/akash/Desktop/Smartglass/log.txt 2>&1
