
import cv2
import pytesseract
import re
import numpy as np
import os
import time


class OCRProcessor:
    def __init__(self, prefer_offline=True, save_debug=True):
        self.prefer_offline = prefer_offline
        self.save_debug = save_debug
        self.debug_dir = "/home/akash/Desktop/Smartglass/ocr_debug"
        os.makedirs(self.debug_dir, exist_ok=True)

    def _save_debug(self, name, image):
        try:
            if self.save_debug and image is not None:
                cv2.imwrite(os.path.join(self.debug_dir, name), image)
        except Exception:
            pass

    def _crop_center_region(self, frame):
        h, w = frame.shape[:2]

        x1 = int(w * 0.10)
        y1 = int(h * 0.18)
        x2 = int(w * 0.90)
        y2 = int(h * 0.82)

        cropped = frame[y1:y2, x1:x2]
        return cropped if cropped is not None and cropped.size > 0 else frame

    def _normalize_text(self, text):
        if not text:
            return None

        text = text.replace("\n", " ").replace("\r", " ")
        text = re.sub(r"\s+", " ", text)
        text = re.sub(r"[^A-Za-z0-9.,:;!?()\-/'%$@ ]+", " ", text)
        text = re.sub(r"\s+", " ", text).strip()

        return text if text else None

    def _looks_like_garbage(self, text):
        if not text:
            return True

        cleaned = text.strip()
        if len(cleaned) < 4:
            return True

        letters = sum(c.isalpha() for c in cleaned)
        digits = sum(c.isdigit() for c in cleaned)
        spaces = sum(c.isspace() for c in cleaned)
        useful = letters + digits + spaces

        if len(cleaned) == 0:
            return True

        useful_ratio = useful / len(cleaned)
        if useful_ratio < 0.60:
            return True

        words = cleaned.split()
        if not words:
            return True

        if len(words) < 2:
            return True

        short_words = sum(1 for w in words if len(w) <= 1)
        if len(words) >= 4 and short_words > len(words) * 0.4:
            return True

        useful_words = sum(1 for w in words if len(w) >= 3)
        if len(words) >= 3 and useful_words == 0:
            return True

        if len(cleaned) > 180:
            avg_word_len = sum(len(w) for w in words) / max(len(words), 1)
            if avg_word_len < 3.2:
                return True

        return False

    def _text_score(self, text):
        text = self._normalize_text(text)
        if not text:
            return 0

        if self._looks_like_garbage(text):
            return 0

        words = text.split()
        letters = sum(c.isalpha() for c in text)
        digits = sum(c.isdigit() for c in text)

        score = 0
        score += min(len(text), 120)
        score += len(words) * 15
        score += letters
        score += digits * 2

        if 8 <= len(text) <= 140:
            score += 40

        score += sum(8 for w in words if len(w) >= 3)

        return score

    def _choose_best_text(self, candidates):
        best_text = None
        best_score = -1

        for text in candidates:
            normalized = self._normalize_text(text)
            score = self._text_score(normalized)
            if score > best_score:
                best_score = score
                best_text = normalized

        return best_text

    def _blur_score(self, frame):
        if frame is None:
            return 0.0

        if len(frame.shape) == 2:
            gray = frame
        else:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        return cv2.Laplacian(gray, cv2.CV_64F).var()

    def _prepare_variants(self, frame):
        cropped = frame.copy()

        if len(cropped.shape) == 2:
            gray = cropped.copy()
        else:
            gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)

        gray_big = cv2.resize(gray, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)

        denoised = cv2.bilateralFilter(gray_big, 9, 75, 75)

        eq = cv2.equalizeHist(denoised)

        kernel = np.array([
            [-1, -1, -1],
            [-1,  9, -1],
            [-1, -1, -1]
        ])
        sharp = cv2.filter2D(eq, -1, kernel)

        _, otsu = cv2.threshold(sharp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        adaptive = cv2.adaptiveThreshold(
            sharp,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31,
            11
        )

        morph_kernel = np.ones((2, 2), np.uint8)
        otsu = cv2.morphologyEx(otsu, cv2.MORPH_OPEN, morph_kernel)
        adaptive = cv2.morphologyEx(adaptive, cv2.MORPH_OPEN, morph_kernel)

        sharp = cv2.copyMakeBorder(sharp, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
        otsu = cv2.copyMakeBorder(otsu, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
        adaptive = cv2.copyMakeBorder(adaptive, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)

        return {
            "cropped": cropped,
            "gray_big": gray_big,
            "sharp": sharp,
            "otsu": otsu,
            "adaptive": adaptive
        }

    def _offline_ocr(self, frame):
        try:
            variants = self._prepare_variants(frame)
            timestamp = int(time.time())

            self._save_debug(f"{timestamp}_1_cropped.jpg", variants["cropped"])
            self._save_debug(f"{timestamp}_2_gray_big.jpg", variants["gray_big"])
            self._save_debug(f"{timestamp}_3_sharp.jpg", variants["sharp"])
            self._save_debug(f"{timestamp}_4_otsu.jpg", variants["otsu"])
            self._save_debug(f"{timestamp}_5_adaptive.jpg", variants["adaptive"])

            images = [
                variants["otsu"],
                variants["adaptive"],
                variants["sharp"],
            ]

            config = "--oem 3 --psm 6"

            best_text = None
            best_conf = -1

            for img in images:
                try:
                    data = pytesseract.image_to_data(
                        img,
                        config=config,
                        output_type=pytesseract.Output.DICT
                    )

                    words = []
                    confs = []

                    n = len(data["text"])
                    for i in range(n):
                        word = str(data["text"][i]).strip()
                        try:
                            conf = float(data["conf"][i])
                        except Exception:
                            conf = -1

                        if word and conf > 50:
                            words.append(word)
                            confs.append(conf)

                    if words:
                        text = " ".join(words).strip()
                        avg_conf = sum(confs) / len(confs)

                        if avg_conf > best_conf:
                            best_conf = avg_conf
                            best_text = text

                except Exception:
                    pass

            print(f"[OCR] Offline raw text: {best_text}")
            return best_text

        except Exception as e:
            print(f"[OCR] Offline OCR error: {e}")
            return None

    def _clean_text(self, raw_text):
        text = self._normalize_text(raw_text)
        if not text:
            return None

        if self._looks_like_garbage(text):
            return None

        words = text.split()
        filtered_words = [w for w in words if len(w) >= 2]

        if len(filtered_words) < 2:
            return None

        cleaned = " ".join(filtered_words)
        return cleaned[:120]

    def process_frame(self, frame):
        if frame is None:
            return None

        blur = self._blur_score(frame)
        print(f"[OCR] Blur score: {blur:.2f}")

        if blur < 25:
            print("[OCR] Frame too blurry for OCR")
            return None

        text = self._offline_ocr(frame)
        return self._clean_text(text)

    def read_text_from_frame(self, frame):
        if frame is None:
            return None
        return self.process_frame(frame)