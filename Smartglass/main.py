
import os
import sys

# Hide Python/audio warning noise before imports
os.environ["PYTHONWARNINGS"] = "ignore"
os.environ["ALSA_CARD"] = "default"
os.environ["ALSA_PCM_CARD"] = "0"
os.environ["ALSA_CTL_CARD"] = "0"
os.environ["QT_QPA_FONTDIR"] = "/usr/share/fonts/truetype/dejavu"


def suppress_stderr():
    try:
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, 2)
    except Exception:
        pass


suppress_stderr()

import time
import threading
import cv2
import requests

from voice_utils import VoiceAssistant
from gps_utils import GPSModule
from ocr_utils import OCRProcessor
from vision_utils import VisionSystem


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, "coco_ssd_v2.tflite")
LABELS_PATH = os.path.join(SCRIPT_DIR, "coco_labels.txt")


class SmartGlassApp:
    def __init__(self):
        print("[APP] Initializing SmartGlassApp...", flush=True)

        self.running = True
        self.is_stopping = False
        self.listener_thread = None
        self.waiting_for_destination = False
        self.task_in_progress = False
        self.last_read_text_time = 0

        # Pending actions for main thread
        self.pending_start_vision = False
        self.pending_stop_vision = False
        self.pending_read_text = False
        self.pending_location = False
        self.pending_note = False
        self.pending_navigation_destination = None
        self.pending_shutdown = False
        
        self.device_id = "rpi5_01"
        self.server_url = "http://127.0.0.1:8000"
        self.last_lat = 0.0
        self.last_lon = 0.0
        self.last_speed = 0.0
        self.heartbeat_thread = None

        self.voice = VoiceAssistant()
        print("[APP] VoiceAssistant ready", flush=True)

        self.gps = GPSModule(port="/dev/ttyACM0", baudrate=9600)
        print("[APP] GPSModule ready", flush=True)

        self.ocr = OCRProcessor(prefer_offline=True)
        print("[APP] OCRProcessor ready", flush=True)

        self.vision = VisionSystem(
            model_path=MODEL_PATH,
            labels_path=LABELS_PATH,
            speaker_callback=self.safe_speak
        )
        print("[APP] VisionSystem ready", flush=True)
    
    def send_device_ping(self):
        try:
            payload = {
                "device_id": self.device_id,
                "lat": self.last_lat,
                "lon": self.last_lon,
                "speed": self.last_speed
            }

            response = requests.post(
                f"{self.server_url}/api/device/ping",
                json=payload,
                timeout=5
            )

            print(f"[IOT] Ping sent: {response.status_code} {response.text}", flush=True)

        except Exception as e:
            print(f"[IOT] Ping error: {e}", flush=True)


    def heartbeat_loop(self):
        while self.running and not self.is_stopping:
            try:
                # GPS bata value aayo bhane yaha update garna sakincha
                if hasattr(self.gps, "latitude"):
                    self.last_lat = self.gps.latitude or 0.0
                if hasattr(self.gps, "longitude"):
                    self.last_lon = self.gps.longitude or 0.0
                if hasattr(self.gps, "speed"):
                    self.last_speed = self.gps.speed or 0.0
            except Exception as e:
                print(f"[IOT] GPS read error: {e}", flush=True)

            self.send_device_ping()
            time.sleep(10)
        
    
    def safe_speak(self, text):
        if not text:
            return
        if not self.running or self.is_stopping:
            return
        try:
            self.voice.speak(text)
        except Exception as e:
            print(f"[APP] Speak error: {e}", flush=True)

    def start_gps(self):
        print("[APP] Starting GPS...", flush=True)
        try:
            gps_ok = self.gps.start()
            if gps_ok is False:
                print("[APP] GPS start returned False", flush=True)
        except Exception as e:
            print(f"[APP] GPS start error: {e}", flush=True)

    def start_voice_listener(self):
        print("[APP] Starting voice listener thread...", flush=True)
        self.listener_thread = threading.Thread(
            target=self.voice.listen_loop,
            args=(self.handle_command,),
            daemon=True
        )
        self.listener_thread.start()

    def start_vision(self):
        try:
            if self.vision.is_active():
                print("[APP] Vision already running", flush=True)
                self.voice.speak("Vision is already running.")
                return

            self.vision.speaker_callback = self.safe_speak
            self.vision.pause_announcements = False

            ok = self.vision.start()
            if ok and self.vision.is_active():
                print("[APP] Vision started", flush=True)
                self.voice.speak("Vision started.")
            else:
                print("[APP] Camera not available", flush=True)
                self.voice.speak("Camera not available.")
        except Exception as e:
            print(f"[APP] Vision start error: {e}", flush=True)
            self.voice.speak("Unable to start vision.")

    def stop_vision(self, announce=True):
        try:
            self.vision.pause_announcements = True
            self.vision.active = False
            self.vision.speaker_callback = None
            self.vision.stop()
            print("[APP] Vision stopped", flush=True)

            if announce:
                self.voice.speak("Vision stopped.")
        except Exception as e:
            print(f"[APP] Vision stop error: {e}", flush=True)
            if announce:
                self.voice.speak("Unable to stop vision.")

    def pause_vision_for_task(self):
        was_running = self.vision.is_active()

        if was_running:
            try:
                self.vision.pause_announcements = True
                self.vision.active = False
                self.vision.speaker_callback = None
                self.vision.stop()
                print("[APP] Vision paused", flush=True)
            except Exception as e:
                print(f"[APP] Vision pause error: {e}", flush=True)

        return was_running

    def resume_vision_after_task(self, was_running):
        if not was_running:
            return
        if not self.running or self.is_stopping:
            return

        try:
            self.vision.speaker_callback = self.safe_speak
            self.vision.pause_announcements = False

            ok = self.vision.start()
            if ok and self.vision.is_active():
                print("[APP] Vision resumed", flush=True)
        except Exception as e:
            print(f"[APP] Vision resume error: {e}", flush=True)

    def capture_frame_for_ocr(self):
        frame = None
        started_here = False

        try:
            time.sleep(0.5)

            self.vision.speaker_callback = None
            self.vision.pause_announcements = True

            # Only start camera if not already running
            if not self.vision.is_active():
                ok = self.vision.start()
                if not ok:
                    return None
                started_here = True
                time.sleep(3.0)
            else:
                # Camera is already active; do not restart it
                time.sleep(0.4)

            best_frame = None
            best_score = -1.0

            for _ in range(15):
                ret, temp_frame = self.vision.camera.read()
                if ret and temp_frame is not None:
                    try:
                        h, w = temp_frame.shape[:2]

                        # OCR crop focused on center reading area
                        x1 = int(w * 0.18)
                        y1 = int(h * 0.28)
                        x2 = int(w * 0.82)
                        y2 = int(h * 0.72)

                        cropped = temp_frame[y1:y2, x1:x2]

                        if cropped is None or cropped.size == 0:
                            cropped = temp_frame

                        gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)

                        # 🔥 NEW: improve contrast
                        gray = cv2.equalizeHist(gray)

                        # 🔥 NEW: reduce noise
                        gray = cv2.GaussianBlur(gray, (5, 5), 0)

                        # 🔥 NEW: threshold (makes text black-white)
                        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

                        # use threshold image for OCR + blur score
                        score = cv2.Laplacian(thresh, cv2.CV_64F).var()

                        print(f"[APP] OCR frame blur score: {score:.2f}", flush=True)

                        if score > best_score:
                            best_score = score
                            best_frame = cropped.copy()

                    except Exception:
                        try:
                            best_frame = temp_frame.copy()
                        except Exception:
                            pass

                time.sleep(0.1)

            print(f"[APP] Best OCR frame score: {best_score:.2f}", flush=True)

            if best_score < 160:
                print("[APP] OCR frame rejected: too blurry", flush=True)
                return None

            frame = best_frame

        except Exception as e:
            print(f"[APP] OCR capture error: {e}", flush=True)

        finally:
            try:
                self.vision.pause_announcements = True
                self.vision.speaker_callback = None

                # Stop camera only if OCR started it
                if started_here:
                    self.vision.active = False
                    self.vision.stop()
                    print("[APP] OCR temporary camera stopped", flush=True)

                time.sleep(0.5)
            except Exception:
                pass

        return frame

    def is_text_good_enough(self, text):
        if not text:
            return False

        text = text.strip()
        if len(text) < 5:
            return False

        words = text.split()
        if len(words) < 2:
            return False

        if len(text) > 220:
            return False

        short_words = sum(1 for w in words if len(w) <= 2)
        if len(words) >= 5 and short_words > len(words) * 0.6:
            return False

        return True

    def shorten_text_for_speech(self, text):
        if not text:
            return None

        text = text.strip()
        if len(text) <= 160:
            return text

        cut = text[:160]
        last_space = cut.rfind(" ")
        if last_space > 40:
            cut = cut[:last_space]

        return cut + "."

    def read_text(self):
        if self.task_in_progress:
            return

        self.task_in_progress = True
        was_running = self.vision.is_active()

        try:
            self.voice.speak("Reading text. Please hold still and keep the text in the center.")
            time.sleep(0.8)

            # If vision already running, do not stop camera.
            # Just pause announcements and use same camera.
            if was_running:
                self.vision.pause_announcements = True
                self.vision.speaker_callback = None
                time.sleep(0.5)

            frame = self.capture_frame_for_ocr()

            if frame is None:
                self.voice.speak("I could not capture a clear frame. Please hold it closer, steady, and in good light.")
                return

            text = self.ocr.read_text_from_frame(frame)

            if self.is_text_good_enough(text):
                print(f"[APP] OCR accepted text: {text}", flush=True)
                speak_text = self.shorten_text_for_speech(text)
                self.voice.speak(speak_text)
            else:
                print("[APP] OCR text rejected as unclear", flush=True)
                self.voice.speak("I could not read clear text. Please hold it closer, steady, and in good light.")

        except Exception as e:
            print(f"[APP] OCR error: {e}", flush=True)
            self.voice.speak("Unable to read text.")

        finally:
            try:
                if was_running and self.running and not self.is_stopping:
                    self.vision.speaker_callback = self.safe_speak
                    self.vision.pause_announcements = False
                    print("[APP] Vision resumed after OCR", flush=True)
                else:
                    self.vision.pause_announcements = True
                    self.vision.speaker_callback = None
                    self.vision.active = False
                    self.vision.stop()
                    print("[APP] Vision stopped after OCR task", flush=True)

            except Exception as e:
                print(f"[APP] Vision resume/cleanup after OCR error: {e}", flush=True)

            self.task_in_progress = False

    def speak_location(self):
        if self.task_in_progress:
            return

        self.task_in_progress = True
        was_running = self.pause_vision_for_task()

        try:
            location_text = self.gps.speak_current_location()
            if location_text:
                self.voice.speak(location_text)
            else:
                self.voice.speak("Location not available.")
        except Exception as e:
            print(f"[APP] GPS location error: {e}", flush=True)
            self.voice.speak("Unable to get current location.")
        finally:
            self.resume_vision_after_task(was_running)
            self.task_in_progress = False

    def run_navigation(self, destination):
        if self.task_in_progress:
            return

        self.task_in_progress = True
        destination = (destination or "").strip()

        if not destination or len(destination) < 2:
            self.voice.speak("Please say the destination clearly.")
            self.task_in_progress = False
            return

        was_running = self.pause_vision_for_task()

        try:
            print(f"[APP] Navigation destination: {destination}", flush=True)

            route_texts = self.gps.get_navigation_steps(destination)
            if not route_texts:
                self.voice.speak("Route not available.")
                return

            first_text = route_texts[0] if route_texts else ""
            if first_text.lower().startswith("route found to"):
                self.voice.speak(f"Navigating to {destination}.")

            for txt in route_texts:
                if txt and txt.strip():
                    self.voice.speak(txt)

        except Exception as e:
            print(f"[APP] Navigation error: {e}", flush=True)
            self.voice.speak("Unable to get navigation.")

        finally:
            self.resume_vision_after_task(was_running)
            self.task_in_progress = False

    def handle_command(self, command):
        command = self.voice.normalize_command((command or "").strip().lower())
        print(f"[APP] Command received: {command}", flush=True)

        if self.is_stopping:
            return False

        if not command or len(command) < 2:
            return True

        # Fix common speech recognition mistakes
        if command in ["start", "star vision", "start vision", "stark vision"]:
            self.pending_start_vision = True
            self.pending_stop_vision = False
            return True

        if command in ["stop", "stop vision", "stock vision"]:
            self.pending_stop_vision = True
            self.pending_start_vision = False
            return True

        # Allow shutdown anytime
        if self.voice.is_exit_command(command):
            self.pending_shutdown = True
            return True

        # Ignore new commands during active task
        if self.task_in_progress:
            print("[APP] Ignoring command while task is in progress", flush=True)
            return True

        if self.waiting_for_destination:
            self.waiting_for_destination = False
            self.pending_navigation_destination = command
            return True

        if self.voice.is_start_vision_command(command):
            self.pending_start_vision = True
            self.pending_stop_vision = False
            return True

        if self.voice.is_stop_vision_command(command):
            self.pending_stop_vision = True
            self.pending_start_vision = False
            return True

        if self.voice.is_read_text_command(command):
            now = time.time()
            if now - self.last_read_text_time < 4:
                print("[APP] Ignoring repeated read text command", flush=True)
                return True

            self.last_read_text_time = now
            self.pending_read_text = True
            return True

        if self.voice.is_location_command(command):
            self.pending_location = True
            return True

        if command in ["note down", "take note", "save note"]:
            self.pending_note = True
            return True

        if command in ["take me", "go", "navigate", "route", "direction", "directions"]:
            self.waiting_for_destination = True
            self.voice.speak("Please say the destination.")
            return True

        destination = self.voice.extract_navigation_destination(command)
        if destination:
            self.pending_navigation_destination = destination
            return True

        if "what time" in command or "current time" in command or "time now" in command:
            current_time = time.strftime("%I:%M %p")
            self.voice.speak(f"The time is {current_time}.")
            return True

        self.voice.speak("Command not recognized.")
        return True

    def process_pending_actions(self):
        if self.pending_shutdown:
            self.pending_shutdown = False
            self.voice.speak("Shutting down smart glasses. Goodbye.")
            self.stop()
            return

        if self.pending_start_vision:
            self.pending_start_vision = False
            self.start_vision()

        if self.pending_stop_vision:
            self.pending_stop_vision = False
            self.stop_vision(announce=True)

        if self.pending_read_text:
            self.pending_read_text = False
            self.read_text()

        if self.pending_location:
            self.pending_location = False
            self.speak_location()

        if self.pending_note:
            self.pending_note = False
            self.voice.speak("Note feature is not added yet.")

        if self.pending_navigation_destination:
            destination = self.pending_navigation_destination
            self.pending_navigation_destination = None
            self.run_navigation(destination)

    def run(self):
        self.start_gps()
        self.start_voice_listener()
        self.heartbeat_thread = threading.Thread(
            target=self.heartbeat_loop,
            daemon=True
        )
        self.heartbeat_thread.start()

        print("[APP] Smart glasses are active", flush=True)
        self.voice.speak("Smart glasses are active. Say start vision to begin.")

        try:
            while self.running:
                self.process_pending_actions()

                if not self.running:
                    break

                if self.vision.is_active():
                    self.vision.run_once()

                    if not self.running:
                        break

                    if not self.vision.handle_window_key():
                        print("[APP] Q pressed. Stopping app.", flush=True)
                        self.stop()
                        break
                else:
                    time.sleep(0.2)

        except Exception as e:
            print(f"[APP] Runtime error: {e}", flush=True)
            self.stop()

    def stop(self):
        if self.is_stopping:
            return

        self.is_stopping = True
        self.running = False
        self.waiting_for_destination = False
        
        try:
            requests.post(
                f"{self.server_url}/api/device/offline",
                json={"device_id": self.device_id},
                timeout=3
            )
            print("[IOT] Device marked offline", flush=True)
        except Exception as e:
            print(f"[IOT] Offline update failed: {e}", flush=True)

        print("[APP] Stopping app...", flush=True)

        try:
            self.vision.pause_announcements = True
            self.vision.active = False
            self.vision.speaker_callback = None
            self.vision.stop()
        except Exception as e:
            print(f"[APP] Vision cleanup error: {e}", flush=True)

        try:
            self.gps.stop()
        except Exception as e:
            print(f"[APP] GPS cleanup error: {e}", flush=True)

        try:
            cv2.destroyAllWindows()
        except Exception as e:
            print(f"[APP] OpenCV cleanup error: {e}", flush=True)

        time.sleep(1.0)
        print("[APP] App stopped", flush=True)


if __name__ == "__main__":
    print("[APP] main.py started", flush=True)

    app = None
    try:
        app = SmartGlassApp()
        app.run()
    except KeyboardInterrupt:
        print("\n[APP] KeyboardInterrupt received", flush=True)
    except Exception as e:
        print(f"[APP] Fatal error: {e}", flush=True)
    finally:
        if app:
            try:
                app.stop()
            except Exception as e:
                print(f"[APP] Final cleanup error: {e}", flush=True)