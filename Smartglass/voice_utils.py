

import os
import time
import platform
import threading
import speech_recognition as sr
import pyttsx3


class VoiceAssistant:
    def __init__(self):
        self.is_mac = platform.system() == "Darwin"

        self.recognizer = sr.Recognizer()
        self.recognizer.energy_threshold = 300
        self.recognizer.dynamic_energy_threshold = True
        self.recognizer.pause_threshold = 0.8
        self.recognizer.non_speaking_duration = 0.5
        self.recognizer.phrase_threshold = 0.3

        self.sample_rate = 16000
        self.chunk_size = 1024
        self.mic_index = self._get_best_mic_index()

        self.engine_lock = threading.Lock()
        self.is_speaking = False
        self.last_speech_time = 0

        self.last_tts_text = ""
        self.last_tts_time = 0

        if not self.is_mac:
            self.engine = pyttsx3.init()
            try:
                self.engine.setProperty("rate", 165)
            except Exception:
                pass

    def _get_best_mic_index(self):
        try:
            names = sr.Microphone.list_microphone_names()
            print("Available microphones:")

            for i, name in enumerate(names):
                print(f"  {i}: {name}")

            preferred_words = [
                "usb pnp sound device",
                "usb audio",
                "headset",
                "microphone",
                "mic"
            ]

            for i, name in enumerate(names):
                n = name.lower()
                if any(word in n for word in preferred_words):
                    print(f"Using microphone index {i}: {name}")
                    return i

            for i, name in enumerate(names):
                if "pulse" in name.lower():
                    print(f"Using pulse microphone index {i}: {name}")
                    return i

            for i, name in enumerate(names):
                if "default" in name.lower():
                    print(f"Using default microphone index {i}: {name}")
                    return i

            if names:
                print(f"Using fallback microphone index 0: {names[0]}")
                return 0

        except Exception as e:
            print(f"Microphone detection error: {e}")

        return None

    def normalize_command(self, text):
        if not text:
            return ""

        cmd = text.lower().strip()

        replacements = {
            # shutdown variations
            "shut down": "shutdown",
            "shutting down": "shutdown",
            "short down": "shutdown",
            "sut down": "shutdown",
            "shot down": "shutdown",
            "sit down": "shutdown",
            "sat down": "shutdown",
            "power down": "shutdown",
            "turn off": "shutdown",
            "switch off": "shutdown",

            # goodbye
            "good by": "goodbye",
            "good bye": "goodbye",

            # start vision variations
            "vision on": "start vision",
            "camera on": "start vision",
            "open vision": "start vision",
            "open camera": "start vision",
            "start vis": "start vision",
            "start fission": "start vision",
            "start machine": "start vision",
            "start bijan": "start vision",
            "start bhajan": "start vision",
            "start visionionion": "start vision",
            "start visionion": "start vision",

            # stop vision variations
            "vision off": "stop vision",
            "camera off": "stop vision",
            "close vision": "stop vision",
            "close camera": "stop vision",
            "turn off vision": "stop vision",
            "turn off camera": "stop vision",
            "stop the vision": "stop vision",
            "stop vis": "stop vision",

            # read text variations
            "read this": "read text",
            "read dis": "read text",
            "read the text": "read text",
            "read it": "read text",
            "scan this": "read text",
            "scan text": "read text",
            "what is written": "read text",
            "whats written": "read text",
            "what's written": "read text",

            # location
            "where am i now": "where am i",
            "my current location": "where am i",

            # navigation variations
            "take me too": "take me to",
            "go too": "go to",
            "navigate too": "navigate to",
            "directions to": "direction to",
        }

        for old, new in replacements.items():
            cmd = cmd.replace(old, new)

        return " ".join(cmd.split())

    def speak(self, text):
        if not text:
            return

        now = time.time()
        if text == self.last_tts_text and (now - self.last_tts_time) < 2:
            return

        self.last_tts_text = text
        self.last_tts_time = now

        print(f"Assistant: {text}")
        self.is_speaking = True

        try:
            if self.is_mac:
                safe_text = text.replace("'", "")
                os.system(f"say '{safe_text}'")
            else:
                with self.engine_lock:
                    self.engine.say(text)
                    self.engine.runAndWait()
        except Exception as e:
            print(f"TTS error: {e}")
        finally:
            self.last_speech_time = time.time()
            self.is_speaking = False

    def recognize_audio(self, audio):
        try:
            text = self.recognizer.recognize_google(audio, language="en-US").lower().strip()
            return self.normalize_command(text)

        except sr.UnknownValueError:
            try:
                text = self.recognizer.recognize_google(audio, language="ne-NP").lower().strip()
                return self.normalize_command(text)
            except sr.UnknownValueError:
                return None

        except sr.RequestError as e:
            print(f"Speech service error: {e}")
            return None

    def listen_loop(self, callback):
        if self.mic_index is None:
            print("No microphone found.")
            return

        try:
            with sr.Microphone(
                device_index=self.mic_index,
                sample_rate=self.sample_rate,
                chunk_size=self.chunk_size
            ) as source:
                print("Adjusting microphone for ambient noise...")
                self.recognizer.adjust_for_ambient_noise(source, duration=2)

            print("Voice listener active...")

        except Exception as e:
            print(f"Microphone open error: {e}")
            return

        while True:
            try:
                if self.is_speaking:
                    time.sleep(0.2)
                    continue

                if time.time() - self.last_speech_time < 0.6:
                    time.sleep(0.2)
                    continue

                with sr.Microphone(
                    device_index=self.mic_index,
                    sample_rate=self.sample_rate,
                    chunk_size=self.chunk_size
                ) as source:
                    audio = self.recognizer.listen(
                        source,
                        timeout=None,
                        phrase_time_limit=4
                    )

                command = self.recognize_audio(audio)

                if command:
                    command = self.normalize_command(command)
                    print(f"Heard: {command}")
                    should_continue = callback(command)
                    if should_continue is False:
                        break

            except Exception as e:
                print(f"Voice listener error: {e}")
                time.sleep(1.5)

    def is_exit_command(self, command):
        command = self.normalize_command(command)

        keywords = [
            "shutdown",
            "bye",
            "exit",
            "quit",
            "goodbye",
            "power off",
            "turn off",
            "stop",
            "stop smart glass",
            "stop smart glasses",
            "close app"
        ]
        return any(word in command for word in keywords)

    def is_start_vision_command(self, command):
        command = self.normalize_command(command)

        phrases = [
            "start vision",
            "start camera",
            "open camera",
            "open vision"
        ]
        return any(p in command for p in phrases) or command == "start"

    def is_stop_vision_command(self, command):
        command = self.normalize_command(command)

        phrases = [
            "stop vision",
            "stop camera",
            "close camera",
            "close vision"
        ]
        return any(p in command for p in phrases)

    def is_read_text_command(self, command):
        command = self.normalize_command(command)

        phrases = ["read text", "read", "scan text"]
        return any(p == command or p in command for p in phrases)

    def is_location_command(self, command):
        command = self.normalize_command(command)

        keywords = [
            "where am i",
            "location",
            "my position",
            "gps",
            "current location"
        ]
        return any(word in command for word in keywords)

    def extract_navigation_destination(self, command):
        if not command:
            return None

        command = self.normalize_command(command)

        patterns = [
            "i am going to ",
            "take me to ",
            "go to ",
            "navigate to ",
            "direction to ",
            "directions to ",
            "route to "
        ]

        for pattern in patterns:
            if command.startswith(pattern):
                destination = command[len(pattern):].strip()
                return destination if destination else None

        return None