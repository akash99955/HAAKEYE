'''from picamera2 import Picamera2
import time
import cv2

picam2 = Picamera2()

# Use STILL config (IMPORTANT)
config = picam2.create_still_configuration(
    main={"size": (2304, 1296)},
)

picam2.configure(config)
picam2.start()

# Let auto settings stabilize
time.sleep(4)

# Capture frame
frame = picam2.capture_array()

# Convert ONLY once
frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

cv2.imwrite("final.jpg", frame)
cv2.imshow("Final Natural", frame)
cv2.waitKey(0)
cv2.destroyAllWindows()

picam2.stop()
picam2.close()'''
from picamera2 import Picamera2
import cv2
import time
import os

picam2 = Picamera2()

config = picam2.create_still_configuration(
    main={"size": (1280, 720)}
)

picam2.configure(config)
picam2.start()

time.sleep(3)

print("Press q to quit")

while True:
    # Capture through Pi JPEG pipeline
    picam2.capture_file("temp_preview.jpg")
    frame = cv2.imread("temp_preview.jpg")

    if frame is not None:
        cv2.imshow("Natural Camera Preview", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

picam2.stop()
cv2.destroyAllWindows()

if os.path.exists("temp_preview.jpg"):
    os.remove("temp_preview.jpg")