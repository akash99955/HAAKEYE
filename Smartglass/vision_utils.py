
import time
import cv2
import numpy as np
import os
import threading

try:
    from picamera2 import Picamera2
    PICAMERA_AVAILABLE = True
except Exception:
    PICAMERA_AVAILABLE = False


class CameraManager:
    def __init__(self):
        self.picam2 = None
        self.mode = None
        self.started = False
        self.temp_image_path = "temp_frame.jpg"
        self.lock = threading.Lock()
        self.last_stop_time = 0

    def start(self):
        with self.lock:
            if self.started and self.picam2 is not None:
                return True

            self._force_close()

            elapsed = time.time() - self.last_stop_time
            if elapsed < 2.5:
                time.sleep(2.5 - elapsed)

            if not PICAMERA_AVAILABLE:
                print("Picamera2 is not available")
                return False

            for attempt in range(3):
                try:
                    print(f"[VISION] Starting camera attempt {attempt + 1}")

                    self.picam2 = Picamera2()

                    # KEEP SAME COLOR PIPELINE
                    config = self.picam2.create_still_configuration(
                        main={"size": (1280, 720)}
                    )

                    self.picam2.configure(config)

                    # Camera Module 3 autofocus
                    try:
                        self.picam2.set_controls({"AfMode": 2})
                    except Exception:
                        pass

                    time.sleep(1.0)
                    self.picam2.start()
                    time.sleep(3.0)

                    ok = False
                    for _ in range(5):
                        try:
                            frame = self.picam2.capture_array()
                            if frame is not None and frame.size > 0:
                                ok = True
                                break
                        except Exception:
                            pass
                        time.sleep(0.4)

                    if not ok:
                        raise RuntimeError("No valid frame received")

                    self.mode = "picamera2"
                    self.started = True
                    print("Camera started with Picamera2")
                    return True

                except Exception as e:
                    print(f"Picamera2 start attempt {attempt + 1} failed: {e}")
                    self._force_close()
                    time.sleep(2.5)

            print("[VISION] Camera could not start after retries")
            return False

    def read(self):
        with self.lock:
            if not self.started or self.picam2 is None:
                return False, None

            try:
                frame = self.picam2.capture_array()

                if frame is None or frame.size == 0:
                    return False, None

                # Convert for OpenCV use
                if len(frame.shape) == 3 and frame.shape[2] == 4:
                    frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)
                elif len(frame.shape) == 3 and frame.shape[2] == 3:
                    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

                return True, frame

            except Exception as e:
                print(f"Camera read error: {e}")
                return False, None

    def is_started(self):
        return self.started

    def _force_close(self):
        self.started = False
        self.mode = None

        if self.picam2 is not None:
            try:
                self.picam2.stop()
            except Exception:
                pass
            try:
                self.picam2.close()
            except Exception:
                pass

        self.picam2 = None
        self.last_stop_time = time.time()

        try:
            if os.path.exists(self.temp_image_path):
                os.remove(self.temp_image_path)
        except Exception:
            pass

    def stop(self):
        with self.lock:
            self._force_close()


class ObjectDetector:
    def __init__(self, model_path="coco_ssd_v2.tflite", labels_path="coco_labels.txt"):
        self.labels = self._load_labels(labels_path)
        self.interpreter = self._load_model(model_path)
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        self.h_model, self.w_model = self.input_details[0]["shape"][1:3]
        self.is_quantized = (self.input_details[0]["dtype"] == np.uint8)

    def _load_labels(self, path):
        if os.path.exists(path):
            labels = []
            with open(path, "r", encoding="utf-8") as f:
                for line in f.readlines():
                    label = line.strip()
                    parts = label.split(" ", 1)
                    if len(parts) > 1 and parts[0].isdigit():
                        label = parts[1]
                    labels.append(label)
            return labels
        return ["Unknown"]

    def _load_model(self, path):
        try:
            import ai_edge_litert.interpreter as tflite
            return tflite.Interpreter(model_path=path)
        except ImportError:
            try:
                import tflite_runtime.interpreter as tflite
                return tflite.Interpreter(model_path=path)
            except ImportError:
                import tensorflow as tf
                return tf.lite.Interpreter(model_path=path)

    def _estimate_distance_label(self, box_height, frame_height):
        ratio = box_height / max(frame_height, 1)

        if ratio > 0.65:
            return "very close"
        elif ratio > 0.45:
            return "close"
        elif ratio > 0.28:
            return "near"
        elif ratio > 0.18:
            return "a bit far"
        else:
            return "far"

    def _estimate_distance_meters(self, box_height_pixels):
        real_person_height = 1.7
        focal_length_pixels = 700

        if box_height_pixels <= 0:
            return None

        distance = (real_person_height * focal_length_pixels) / box_height_pixels
        return round(distance, 2)

    def detect(self, frame):
        h_orig, w_orig = frame.shape[:2]
        img = cv2.resize(frame, (self.w_model, self.h_model))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if self.is_quantized:
            input_data = np.expand_dims(img, axis=0)
        else:
            input_data = (img.astype(np.float32) - 127.5) / 127.5
            input_data = np.expand_dims(input_data, axis=0)

        self.interpreter.set_tensor(self.input_details[0]["index"], input_data)
        self.interpreter.invoke()

        boxes_raw = self.interpreter.get_tensor(self.output_details[0]["index"])[0]
        classes_raw = self.interpreter.get_tensor(self.output_details[1]["index"])[0]
        scores_raw = self.interpreter.get_tensor(self.output_details[2]["index"])[0]
        count = int(self.interpreter.get_tensor(self.output_details[3]["index"])[0])

        temp_boxes = []
        temp_scores = []
        temp_classes = []
        threshold = 0.40

        for i in range(count):
            score = float(scores_raw[i])
            if score > threshold:
                ymin, xmin, ymax, xmax = boxes_raw[i]

                left = max(0, int(xmin * w_orig))
                top = max(0, int(ymin * h_orig))
                width = int((xmax - xmin) * w_orig)
                height = int((ymax - ymin) * h_orig)

                if width <= 0 or height <= 0:
                    continue
            

                temp_boxes.append([left, top, width, height])
                temp_scores.append(score)
                temp_classes.append(int(classes_raw[i]))

        indices = cv2.dnn.NMSBoxes(temp_boxes, temp_scores, threshold, 0.4)

        results = []
        if len(indices) > 0:
            for i in indices.flatten():
                box = temp_boxes[i]
                score = temp_scores[i]
                class_id = temp_classes[i]

                label = self.labels[class_id] if class_id < len(self.labels) else "unknown object"
                if label == "???":
                    label = "unknown object"

                label = label.lower()
                allowed_classes = {
                    "person", "traffic light", "stop sign",
                    "bottle", "book", "mouse", "remote",
                    "cell phone", "chair", "laptop", "keyboard"
                }

                if label not in allowed_classes:
                    continue

                center_x = (box[0] + box[2] / 2) / max(w_orig, 1)
                if center_x < 0.35:
                    pos = "on your left"
                elif center_x > 0.65:
                    pos = "on your right"
                else:
                    pos = "ahead"

                distance_label = None
                distance_meters = None

                if label == "person":
                    distance_label = self._estimate_distance_label(box[3], h_orig)
                    distance_meters = self._estimate_distance_meters(box[3])

                results.append({
                    "label": label,
                    "score": score,
                    "pos": pos,
                    "box": (box[0], box[1], box[0] + box[2], box[1] + box[3]),
                    "distance_label": distance_label,
                    "distance_meters": distance_meters,
                    "box_height": box[3],
                    "box_width": box[2]
                })

        return results


class VisionSystem:
    PRIORITY_HIGH = {
        "person", "car", "bus", "truck", "motorcycle",
        "bicycle", "traffic light", "stop sign"
    }

    PRIORITY_MED = {
        "dog", "cat", "chair", "couch", "bed",
        "dining table", "bench", "backpack", "door"
    }

    VEHICLE_LABELS = {"car", "bus", "truck", "motorcycle", "bicycle"}
    FURNITURE_WARNINGS = {"chair", "couch", "bench", "bed", "dining table"}
    DOOR_LABELS = {"door"}
    STAIR_LABELS = {"stairs", "stair", "step", "steps"}

    def __init__(self, model_path, labels_path, speaker_callback=None):
        self.camera = CameraManager()
        self.detector = ObjectDetector(model_path, labels_path)
        self.speaker_callback = speaker_callback

        self.active = False
        self.current_frame = None
        self.pause_announcements = False

        self.last_announced = {}
        self.global_last_speech_time = 0
        self.last_spoken_sentence = ""
        self.last_spoken_time = 0
        self.last_seen_label = None
        self.same_label_count = 0

        self.last_traffic_signal = None
        self.last_traffic_signal_time = 0
        self.last_stop_sign_time = 0
        self.last_warning_time = {}

    def is_active(self):
        return self.active and self.camera.is_started()

    def start(self):
        if self.is_active():
            return True

        ok = self.camera.start()
        self.active = bool(ok and self.camera.is_started())
        return self.active

    def stop(self):
        self.pause_announcements = True
        self.active = False
        self.current_frame = None
        self.camera.stop()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass

    def speak(self, text):
        if not text or self.pause_announcements or not self.active:
            return

        now = time.time()

        if text == self.last_spoken_sentence and (now - self.last_spoken_time) < 8:
            return

        self.last_spoken_sentence = text
        self.last_spoken_time = now

        if self.speaker_callback and not self.pause_announcements and self.active:
            self.speaker_callback(text)

    def get_current_frame(self):
        return None if self.current_frame is None else self.current_frame.copy()

    def _get_priority(self, label):
        if label in self.PRIORITY_HIGH:
            return 2
        if label in self.PRIORITY_MED:
            return 1
        return 0

    def _detect_traffic_light_color(self, frame, box):
        try:
            x1, y1, x2, y2 = box
            h, w = frame.shape[:2]

            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w, x2)
            y2 = min(h, y2)

            if x2 <= x1 or y2 <= y1:
                return None

            roi = frame[y1:y2, x1:x2]
            if roi is None or roi.size == 0:
                return None

            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

            lower_red1 = np.array([0, 100, 100])
            upper_red1 = np.array([10, 255, 255])
            lower_red2 = np.array([160, 100, 100])
            upper_red2 = np.array([180, 255, 255])

            lower_green = np.array([40, 70, 70])
            upper_green = np.array([90, 255, 255])

            lower_yellow = np.array([18, 100, 100])
            upper_yellow = np.array([35, 255, 255])

            red_mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
            red_mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
            red_mask = cv2.bitwise_or(red_mask1, red_mask2)

            green_mask = cv2.inRange(hsv, lower_green, upper_green)
            yellow_mask = cv2.inRange(hsv, lower_yellow, upper_yellow)

            red_pixels = cv2.countNonZero(red_mask)
            green_pixels = cv2.countNonZero(green_mask)
            yellow_pixels = cv2.countNonZero(yellow_mask)
            total_pixels = roi.shape[0] * roi.shape[1]

            if total_pixels == 0:
                return None

            red_ratio = red_pixels / total_pixels
            green_ratio = green_pixels / total_pixels
            yellow_ratio = yellow_pixels / total_pixels

            if red_ratio > 0.03 and red_pixels > green_pixels and red_pixels > yellow_pixels:
                return "red"

            if green_ratio > 0.03 and green_pixels > red_pixels and green_pixels > yellow_pixels:
                return "green"

            if yellow_ratio > 0.03 and yellow_pixels > red_pixels and yellow_pixels > green_pixels:
                return "yellow"

            return None

        except Exception as e:
            print(f"Traffic light detection error: {e}")
            return None

    def _is_large_ahead_object(self, obj, frame_shape):
        h, w = frame_shape[:2]
        x1, y1, x2, y2 = obj["box"]
        box_h = y2 - y1
        box_w = x2 - x1

        center_x = (x1 + x2) / 2
        center_ratio = center_x / max(w, 1)

        return (
            0.30 <= center_ratio <= 0.70 and
            box_h > h * 0.22 and
            box_w > w * 0.10
        )

    def _build_sentence(self, obj):
        label = obj["label"]

        if label in self.VEHICLE_LABELS:
            return f"{label.capitalize()} {obj['pos']}"

        if label == "stop sign":
            return "Stop sign ahead"

        if label in self.DOOR_LABELS:
            return "Door ahead"

        if label in self.STAIR_LABELS:
            return "Stairs ahead"

        if label in self.FURNITURE_WARNINGS:
            return f"{label.capitalize()} ahead"

        parts = [label]

        if obj.get("distance_label"):
            parts.append(obj["distance_label"])

        if obj.get("distance_meters") is not None:
            parts.append(f"{obj['distance_meters']} meters")

        if obj.get("pos"):
            parts.append(obj["pos"])

        return " ".join(parts)

    def _maybe_warn_special_objects(self, results, frame, now):
        if self.pause_announcements or not self.active:
            return True

        for obj in results:
            label = obj["label"]

            if label == "stop sign":
                if now - self.last_stop_sign_time > 8:
                    self.speak("Stop sign ahead")
                    self.last_stop_sign_time = now
                    self.global_last_speech_time = now
                return True

            if label in self.STAIR_LABELS:
                last_time = self.last_warning_time.get("stairs", 0)
                if now - last_time > 8:
                    self.speak("Stairs ahead")
                    self.last_warning_time["stairs"] = now
                    self.global_last_speech_time = now
                return True

            if label in self.DOOR_LABELS and obj["pos"] == "ahead":
                last_time = self.last_warning_time.get("door", 0)
                if now - last_time > 8:
                    self.speak("Door ahead")
                    self.last_warning_time["door"] = now
                    self.global_last_speech_time = now
                return True

            if label in self.FURNITURE_WARNINGS and self._is_large_ahead_object(obj, frame.shape):
                key = f"{label}_warning"
                last_time = self.last_warning_time.get(key, 0)
                if now - last_time > 10:
                    self.speak(f"{label.capitalize()} ahead")
                    self.last_warning_time[key] = now
                    self.global_last_speech_time = now
                return True

        return False

    def _announce_best_object(self, results, frame, now):
        if self.pause_announcements or not self.active:
            return

        if not results:
            return

        if now - self.global_last_speech_time <= 5:
            return

        if self._maybe_warn_special_objects(results, frame, now):
            return

        best = results[0]
        if best["label"] == self.last_seen_label:
            self.same_label_count += 1
        else:
            self.last_seen_label = best["label"]
            self.same_label_count = 1

        if self.same_label_count < 3:
            return

        if best["label"] == "traffic light":
            return

        cooldown = 8 if best["label"] in self.PRIORITY_HIGH else 12
        key = f"{best['label']}_{best.get('pos', '')}"
        last_time = self.last_announced.get(key, 0)

        if now - last_time > cooldown:
            sentence = self._build_sentence(best)
            self.speak(sentence)
            self.last_announced[key] = now
            self.global_last_speech_time = now

    def _draw_and_handle_traffic(self, frame, results, now):
        for obj in results:
            x1, y1, x2, y2 = obj["box"]
            label = obj["label"]
            display_label = label

            if label == "traffic light":
                color = self._detect_traffic_light_color(frame, (x1, y1, x2, y2))

                if color:
                    display_label = f"traffic light {color}"

                    if (
                        not self.pause_announcements and
                        self.active and
                        (color != self.last_traffic_signal or (now - self.last_traffic_signal_time) > 5)
                    ):
                        if color == "red":
                            self.speak("Wait. Red traffic light.")
                        elif color == "green":
                            self.speak("Go. Green traffic light.")
                        elif color == "yellow":
                            self.speak("Slow down. Yellow traffic light.")

                        self.last_traffic_signal = color
                        self.last_traffic_signal_time = now
                        self.global_last_speech_time = now

            elif label in self.VEHICLE_LABELS:
                display_label = f"{label} {obj['pos']}"

            elif label == "stop sign":
                display_label = "stop sign"

            elif label in self.DOOR_LABELS:
                display_label = "door"

            elif label in self.STAIR_LABELS:
                display_label = "stairs"

            text = display_label
            if obj.get("distance_label") and label == "person":
                text += f" {obj['distance_label']}"
            if obj.get("pos") and label not in self.VEHICLE_LABELS:
                text += f" {obj['pos']}"

            try:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    text,
                    (x1, max(20, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2
                )
            except Exception:
                pass

    def run_once(self):
        if not self.is_active():
            return None

        ret, frame = self.camera.read()
        if not ret or frame is None:
            return None

        if not self.active:
            return None

        self.current_frame = frame.copy()
        results = self.detector.detect(frame)
        results.sort(key=lambda x: (self._get_priority(x["label"]), x["score"]), reverse=True)

        now = time.time()

        self._draw_and_handle_traffic(frame, results, now)

        if self.active and not self.pause_announcements:
            self._announce_best_object(results, frame, now)

        try:
            if self.active:
                cv2.imshow("Smart Glass Vision", frame)
        except Exception:
            pass

        return frame

    def handle_window_key(self):
        try:
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                return False
        except Exception:
            pass
        return True