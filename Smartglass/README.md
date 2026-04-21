# Smart Glasses for the Visually Impaired

**A real time assistive technology prototype to help blind individuals read text and detect objects using smart glasses powered by Raspberry Pi.**

![Project Demo](prototype.jpeg)



---

## Description

This prototype smart glasses system enables visually impaired users to:

- **Read printed or handwritten text**
- **Detect objects in their path**
- **Receive audio feedback in realtime**

The project is designed to be lightweight and runs on **Raspberry Pi 4 and Raspberry Pi 5**, making it portable and affordable for real-world use cases.

> [!IMPORTANT]
> **Raspberry Pi 5 Users**: The Pi 5 uses the new `libcamera` stack. If you encounter camera errors, run the application using `libcamerify python main.py`.

---

## 🛠️ Setup & Installation

### 1. Environment (Recommended for Pi 5 / OS Bookworm)
On newer Raspberry Pi OS versions, you must use a Python Virtual Environment:
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Running the App
- **Raspberry Pi 4:** `python main.py`
- **Raspberry Pi 5 (with Camera Module 3):** 
  ```bash
  libcamerify python main.py
  ```
  *Note: Camera Module 3 supports autofocus. If the image is blurry, `libcamerify` handles the default focus, but you can also use `v4l2-ctl` to manual focus if needed.*

---

## 📷 Camera Module 3 Notes
The Raspberry Pi Camera Module 3 requires the modern `libcamera` stack (standard on Pi 5). 
- **Autofocus:** The module will attempt to autofocus on start.
- **Connection:** Ensure the ribbon cable is inserted into the **CAM/DISP** port (Pi 5 has two, either works but check index in `main.py` if multiple are connected).



---

## Core Features

### Object Detection
- **Script:** `obj_detection.py`
- Uses a **custom trained model (`model.tflite`)** created using **Google Teachable Machine**.
- Trained with over **150+ images per class** listed in `labels.txt`.
- Detects real world objects like bottles, doors, chairs, etc.
- Outputs high confidence detections via audio (`pyttsx3`) and overlayed text.


### 📝 Text Detection (OCR)
- **Script:** `ocr.py`
- Captures image, sends it to a **paid OCR API** for accurate and fast text extraction.
- Raw OCR text is summarized via **Gemini API** to ensure concise and meaningful audio output.
- Alternatives:
  - You **can** use `pytesseract`, but it may be slower and less accurate.
  - Custom OCR models were avoided due to **high computational costs**.



---

 Terminal 1 — Backend Server
bash
cd ~/Desktop/HAAKEYE\ Reports/HAAKEYE\ Software/Smartglass
python3 server.py

Terminal 2 — Smart Glasses App
bash
cd ~/Desktop/Smartglass
python3 main.py

Terminal 3 — Website (Frontend)
bash
cd ~/Desktop/HAAKEYE\ Reports/HAAKEYE\ Software/website
python3 -m http.server 8080                |

