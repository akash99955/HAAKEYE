
import time
import threading
import platform
import math
import re
import html
import serial
import pynmea2
import requests


class GPSModule:
    def __init__(self, port="/dev/ttyACM0", baudrate=9600):
        self.port = port
        self.baudrate = baudrate

        self.ser = None
        self.current_lat = None
        self.current_lon = None
        self.current_speed = 0.0
        self.last_fix_time = 0

        self.is_running = False
        self.is_mac = platform.system() == "Darwin"
        self.read_thread = None

        # Free services
        self.search_url = "https://nominatim.openstreetmap.org/search"
        self.reverse_url = "https://nominatim.openstreetmap.org/reverse"
        self.route_base_url = "https://router.project-osrm.org/route/v1/walking"

        self.http_headers = {
            "User-Agent": "SmartGlassNavigation/1.0 (personal project)",
            "Accept-Language": "en"
        }

    def start(self):
        self.is_running = True

        if self.is_mac:
            self.read_thread = threading.Thread(target=self._mock_loop, daemon=True)
            self.read_thread.start()
            print("GPS mock mode started")
            return True

        try:
            self.ser = serial.Serial(self.port, self.baudrate, timeout=1)
            self.read_thread = threading.Thread(target=self._read_loop, daemon=True)
            self.read_thread.start()
            print(f"GPS started on {self.port}")
            return True
        except Exception as e:
            print(f"GPS Error: {e}")
            self.ser = None
            return False

    def stop(self):
        self.is_running = False
        if self.ser:
            try:
                self.ser.close()
            except Exception:
                pass
            self.ser = None

    def _mock_loop(self):
        import random
        while self.is_running:
            self.current_lat = 27.6915 + (random.random() - 0.5) * 0.0001
            self.current_lon = 85.3420 + (random.random() - 0.5) * 0.0001
            self.current_speed = random.random() * 5
            self.last_fix_time = time.time()
            time.sleep(2)

    def _read_loop(self):
        while self.is_running:
            try:
                if not self.ser:
                    time.sleep(1)
                    continue

                raw = self.ser.readline()
                if not raw:
                    continue

                try:
                    line = raw.decode("ascii", errors="ignore").strip()
                except Exception:
                    continue

                if not line:
                    continue
                if not line.startswith("$"):
                    continue
                if "*" not in line:
                    continue

                try:
                    msg = pynmea2.parse(line)
                except Exception as e:
                    continue

                # RMC
                if line.startswith(("$GPRMC", "$GNRMC")):
                    if getattr(msg, "status", "") == "A":
                        self.current_lat = msg.latitude
                        self.current_lon = msg.longitude
                        self.current_speed = float(msg.spd_over_grnd or 0) * 1.852
                        self.last_fix_time = time.time()
    

                # GGA
                elif line.startswith(("$GPGGA", "$GNGGA")):
                    quality = getattr(msg, "gps_qual", 0)
                    if quality and float(getattr(msg, "latitude", 0) or 0) != 0:
                        self.current_lat = msg.latitude
                        self.current_lon = msg.longitude
                        self.last_fix_time = time.time()


                # GLL
                elif line.startswith(("$GPGLL", "$GNGLL")):
                    if getattr(msg, "status", "") == "A":
                        self.current_lat = msg.latitude
                        self.current_lon = msg.longitude
                        self.last_fix_time = time.time()

            except Exception as e:
                time.sleep(0.05)

    def has_fix(self):
        return (
            self.current_lat is not None and
            self.current_lon is not None and
            (time.time() - self.last_fix_time) < 60
        )

    def get_location(self):
        return {
            "lat": self.current_lat,
            "lon": self.current_lon,
            "speed": self.current_speed,
            "has_fix": self.has_fix()
        }

    def _format_distance(self, meters):
        if meters < 1000:
            return f"{int(round(meters))} meters"
        return f"{meters / 1000:.1f} kilometers"

    def _format_duration_seconds(self, seconds):
        minutes = int(round(seconds / 60))
        if minutes < 1:
            return "less than a minute"
        if minutes == 1:
            return "1 minute"
        return f"{minutes} minutes"

    def _strip_html(self, text):
        if not text:
            return ""
        text = html.unescape(text)
        text = re.sub(r"<[^>]+>", " ", text)
        return " ".join(text.split()).strip()

    def _is_too_vague_destination(self, destination_name):
        if not destination_name:
            return True

        text = destination_name.strip().lower()
        vague_words = {
            "city", "town", "centre", "center", "market",
            "school", "college", "hospital", "mall",
            "station", "park", "road"
        }

        if len(text) < 3:
            return True

        words = text.split()
        if len(words) == 1 and words[0] in vague_words:
            return True

        return False

    def _haversine_meters(self, lat1, lon1, lat2, lon2):
        r = 6371000
        p1 = math.radians(lat1)
        p2 = math.radians(lat2)
        dp = math.radians(lat2 - lat1)
        dl = math.radians(lon2 - lon1)

        a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
        c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
        return r * c

    def reverse_geocode(self):
        loc = self.get_location()
        if not loc["has_fix"]:
            return None

        try:
            response = requests.get(
                self.reverse_url,
                params={
                    "lat": loc["lat"],
                    "lon": loc["lon"],
                    "format": "jsonv2"
                },
                headers=self.http_headers,
                timeout=15
            )
            response.raise_for_status()
            data = response.json()
            return data.get("display_name")
        except Exception:
            return None

    def speak_current_location(self):
        loc = self.get_location()
        if not loc["has_fix"]:
            return "Searching for GPS satellites. Please wait."

        address = self.reverse_geocode()
        if address:
            short_address = address.split(",")
            short_address = ", ".join(short_address[:3]).strip()
            return f"Your current location is near {short_address}."

        return (
            f"Your current location is latitude {loc['lat']:.6f} "
            f"and longitude {loc['lon']:.6f}."
        )

    def geocode_place(self, place_name):
        if not place_name or len(place_name.strip()) < 2:
            return {"error": "Please say the destination clearly."}

        try:
            response = requests.get(
                self.search_url,
                params={
                    "q": place_name,
                    "format": "jsonv2",
                    "limit": 1
                },
                headers=self.http_headers,
                timeout=15
            )
            response.raise_for_status()
            data = response.json()

            if not data:
                return {"error": f"Could not find destination {place_name}."}

            result = data[0]

            return {
                "display_name": result.get("display_name", place_name),
                "lat": float(result["lat"]),
                "lon": float(result["lon"])
            }

        except Exception as e:
            return {"error": f"Place search failed: {e}"}

    def compute_route(self, destination_name):
        if self._is_too_vague_destination(destination_name):
            return {"error": "Destination is too general. Please say a more specific place."}

        loc = self.get_location()
        if not loc["has_fix"]:
            return {"error": "Current GPS location is not available yet."}

        destination = self.geocode_place(destination_name)
        if "error" in destination:
            return destination

        straight_distance = self._haversine_meters(
            loc["lat"], loc["lon"], destination["lat"], destination["lon"]
        )

        if straight_distance > 100000:
            return {"error": "Destination seems too far or unclear. Please say a more specific nearby place."}

        try:
            url = (
                f"{self.route_base_url}/"
                f"{loc['lon']},{loc['lat']};{destination['lon']},{destination['lat']}"
            )

            response = requests.get(
                url,
                params={
                    "overview": "false",
                    "steps": "true",
                    "annotations": "false"
                },
                headers=self.http_headers,
                timeout=20
            )
            response.raise_for_status()
            data = response.json()

            routes = data.get("routes", [])
            if not routes:
                return {"error": "Route not found."}

            route = routes[0]
            legs = route.get("legs", [])
            if not legs:
                return {"error": "Route steps not available."}

            return {
                "destination": destination["display_name"],
                "distance_meters": route.get("distance", 0),
                "duration_seconds": route.get("duration", 0),
                "steps": legs[0].get("steps", [])
            }

        except Exception as e:
            return {"error": f"Route request failed: {e}"}

    def _osrm_step_instruction(self, step):
        maneuver = step.get("maneuver", {})
        step_name = step.get("name", "").strip()
        modifier = maneuver.get("modifier", "")
        step_type = maneuver.get("type", "")

        if step_type == "depart":
            return "Start moving forward"
        if step_type == "arrive":
            return "You have arrived at your destination"
        if step_type == "turn":
            if modifier:
                return f"Turn {modifier}"
            return "Turn"
        if step_type == "new name":
            if step_name:
                return f"Continue onto {step_name}"
            return "Continue forward"
        if step_type == "continue":
            if step_name:
                return f"Continue on {step_name}"
            return "Continue forward"
        if step_type == "end of road":
            if modifier:
                return f"At the end of the road turn {modifier}"
            return "At the end of the road turn"
        if step_type == "fork":
            if modifier:
                return f"Keep {modifier}"
            return "Keep ahead"
        if step_type == "roundabout":
            return "Enter the roundabout"
        if step_type == "merge":
            if modifier:
                return f"Merge {modifier}"
            return "Merge ahead"
        if step_type == "on ramp":
            if modifier:
                return f"Take the ramp {modifier}"
            return "Take the ramp"
        if step_type == "off ramp":
            if modifier:
                return f"Take the exit {modifier}"
            return "Take the exit"
        if step_type == "use lane":
            if modifier:
                return f"Use the lane to go {modifier}"
            return "Use the correct lane"

        if step_name:
            return f"Continue on {step_name}"
        return "Continue"

    def get_navigation_steps(self, destination_name):
        route = self.compute_route(destination_name)

        if not route:
            return ["Route not available."]
        if "error" in route:
            return [route["error"]]

        total_distance = self._format_distance(route["distance_meters"])
        total_time = self._format_duration_seconds(route["duration_seconds"])

        texts = [
            f"Route found to {destination_name}. Total distance is {total_distance}. Estimated time is {total_time}."
        ]

        for step in route["steps"][:10]:
            instruction = self._osrm_step_instruction(step)
            step_distance = self._format_distance(step.get("distance", 0))

            if "arrived at your destination" in instruction.lower():
                texts.append(instruction)
            else:
                texts.append(f"{instruction} for {step_distance}")

        return texts