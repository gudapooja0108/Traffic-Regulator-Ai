import cv2
import time
import numpy as np
from ultralytics import YOLO

# ===============================
# CONFIGURATION
# ===============================

MODEL = "yolov8n.pt"

VEHICLE_CLASSES = ["car", "truck", "bus", "motorcycle", "bicycle"]

VEHICLE_CLEAR_TIME = 2
MAX_WAIT_TIME = 300

RED = (0,0,255)
GREEN = (0,255,0)
YELLOW = (0,255,255)4

# ===============================
# LOAD MODEL
# ===============================

print("Loading YOLOv8 model...")
model = YOLO(MODEL)
print("Model loaded")

# ===============================
# LANE CLASS
# ===============================

class Lane:

    names = ["NORTH","SOUTH","EAST","WEST"]

    def __init__(self, lane_id, x1,y1,x2,y2):

        self.id = lane_id
        self.x1 = x1
        self.y1 = y1
        self.x2 = x2
        self.y2 = y2

        self.vehicles = 0
        self.light = RED
        self.emergency = False

    def draw(self, frame):

        cv2.rectangle(frame,(self.x1,self.y1),(self.x2,self.y2),self.light,3)

        cv2.putText(frame,
                    self.names[self.id],
                    (self.x1+5,self.y1+25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255,255,255),
                    2)

        cv2.putText(frame,
                    f"Vehicles: {self.vehicles}",
                    (self.x1+5,self.y1+55),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    self.light,
                    2)

# ===============================
# CREATE LANES
# ===============================

lanes = [
    Lane(0,0,0,320,240),
    Lane(1,320,0,640,240),
    Lane(2,0,240,320,480),
    Lane(3,320,240,640,480)
]

# ===============================
# SIGNAL CONTROL VARIABLES
# ===============================

current_lane = None
green_end_time = 0
green_duration = 0

# ===============================
# TRAFFIC ESTIMATION
# ===============================

def estimate_clear_time(vehicle_count):
    return vehicle_count * VEHICLE_CLEAR_TIME


def calculate_green_time(vehicle_count):

    clear_time = estimate_clear_time(vehicle_count)

    if clear_time > MAX_WAIT_TIME:
        print("Heavy traffic detected → splitting signal")
        return MAX_WAIT_TIME / 2

    if vehicle_count <= 3:
        return 5
    elif vehicle_count <= 7:
        return 10
    elif vehicle_count <= 12:
        return 15
    else:
        return 20


# ===============================
# EMERGENCY LIGHT DETECTION
# ===============================

def detect_emergency_light(frame):

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    red1 = np.array([0,120,70])
    red2 = np.array([10,255,255])

    mask1 = cv2.inRange(hsv, red1, red2)

    blue1 = np.array([100,150,0])
    blue2 = np.array([140,255,255])

    mask2 = cv2.inRange(hsv, blue1, blue2)

    if np.sum(mask1) > 50000 or np.sum(mask2) > 50000:
        return True

    return False


# ===============================
# VEHICLE DETECTION
# ===============================

def detect_vehicles(frame):

    results = model(frame)

    detections = []

    if results and results[0].boxes:

        for box in results[0].boxes:

            x1,y1,x2,y2 = box.xyxy[0].int().tolist()

            cls = int(box.cls[0])
            name = model.names[cls]

            detections.append((x1,y1,x2,y2,name))

    return detections


# ===============================
# ASSIGN VEHICLES TO LANES
# ===============================

def assign_lanes(frame, detections):

    for lane in lanes:
        lane.vehicles = 0
        lane.emergency = False

    emergency_light = detect_emergency_light(frame)

    for (x1,y1,x2,y2,name) in detections:

        cx = (x1+x2)//2
        cy = (y1+y2)//2

        for lane in lanes:

            if lane.x1 < cx < lane.x2 and lane.y1 < cy < lane.y2:

                if name in VEHICLE_CLASSES:
                    lane.vehicles += 1

                if emergency_light and name in ["truck","bus"]:
                    lane.emergency = True


# ===============================
# SIGNAL CONTROL
# ===============================

def update_signals():

    global current_lane, green_end_time, green_duration

    now = time.time()

    # Emergency priority
    for lane in lanes:

        if lane.emergency:

            current_lane = lane
            green_duration = 15
            green_end_time = now + green_duration

            print("EMERGENCY VEHICLE PRIORITY")

            break

    if now >= green_end_time:

        max_lane = max(lanes, key=lambda x: x.vehicles)

        green_duration = calculate_green_time(max_lane.vehicles)

        current_lane = max_lane
        green_end_time = now + green_duration

        print("Green lane:", max_lane.names[max_lane.id],
              "time:", green_duration)

    for lane in lanes:

        if lane == current_lane:
            lane.light = GREEN
        else:
            lane.light = RED


# ===============================
# MAIN PROGRAM
# ===============================

def main():
    cap = cv2.VideoCapture(0)


    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.resize(frame,(640,480))

        detections = detect_vehicles(frame)

        assign_lanes(frame, detections)

        update_signals()

        # draw detections
        for (x1,y1,x2,y2,name) in detections:

            cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)

            cv2.putText(frame,
                        name,
                        (x1,y1-5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0,255,0),
                        2)

        # draw lanes
        for lane in lanes:
            lane.draw(frame)

        # timer display
        remaining = int(green_end_time - time.time())
        if remaining < 0:
            remaining = 0

        cv2.putText(frame,
                    f"Signal Countdown: {remaining}s",
                    (10,460),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255,255,255),
                    2)

        cv2.imshow("Smart Traffic AI System", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
import cv2
import numpy as np
from ultralytics import YOLO
import time
import os
import subprocess
import sys

# -----------------------------
# CONFIGURATION
# -----------------------------
YOLO_MODEL = "yolov8n.pt"
VEHICLE_CLASSES = ["car", "motorcycle", "bus", "truck", "ambulance"]

YOUTUBE_LINKS = {
    "Lane 1": "https://youtu.be/eO19UTm93GQ",
    "Lane 2": "https://youtu.be/Gr0HpDM8Ki8",
    "Lane 3": "https://youtu.be/cJatWBDNabE",
    "Lane 4": "https://youtu.be/dP1UQ59d0Vw"
}

LANE_VIDEOS = {lane: f"{lane.lower().replace(' ', '')}.mp4" for lane in YOUTUBE_LINKS}

FRAME_WIDTH = 320  # smaller frames = faster inference
FRAME_HEIGHT = 240
DISPLAY_FPS = 0.1  # seconds between updates

RED = (0, 0, 255)
GREEN = (0, 255, 0)

# -----------------------------
# FUNCTION TO DOWNLOAD VIDEO
# -----------------------------
def download_video(youtube_url, filename):
    if os.path.exists(filename):
        return True
    print(f"Downloading {youtube_url} as {filename} ...")
    try:
        subprocess.run([sys.executable, "-m", "pip", "install", "yt-dlp"], check=True)
        subprocess.run(["yt-dlp", youtube_url, "-o", filename], check=True)
        return os.path.exists(filename)
    except Exception as e:
        print(f"Download error: {e}")
        return False

for lane, url in YOUTUBE_LINKS.items():
    success = download_video(url, LANE_VIDEOS[lane])
    if not success:
        print(f"Cannot proceed without {LANE_VIDEOS[lane]}. Exiting.")
        sys.exit()

# -----------------------------
# LOAD YOLO MODEL
# -----------------------------
print("Loading YOLOv8 model...")
model = YOLO(YOLO_MODEL)
print("Model loaded successfully")

# -----------------------------
# OPEN VIDEO CAPTURES
# -----------------------------
lanes = {}
for lane, path in LANE_VIDEOS.items():
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        print(f"Cannot open video for {lane}: {path}")
        continue
    lanes[lane] = cap

if len(lanes) == 0:
    print("No lane videos available. Exiting...")
    sys.exit()

signal_state = {lane: "RED" for lane in lanes.keys()}

# -----------------------------
# HELPER FUNCTIONS
# -----------------------------
def detect_vehicles(frame):
    results = model(frame, conf=0.3, verbose=False)  # disable verbose logging
    vehicle_count = 0
    ambulance_detected = False
    for r in results:
        for box in r.boxes:
            cls = int(box.cls) if hasattr(box.cls, "item") else int(box.cls[0])
            label = model.names[cls]
            if label in VEHICLE_CLASSES:
                vehicle_count += 1
            if label == "ambulance":
                ambulance_detected = True
    return vehicle_count, ambulance_detected

def choose_active_lane(density, ambulance_lane):
    if ambulance_lane:
        return ambulance_lane
    if density:
        return max(density, key=density.get)
    return None

def update_signals(active_lane):
    for lane in signal_state:
        signal_state[lane] = "RED"
    if active_lane:
        signal_state[active_lane] = "GREEN"

# -----------------------------
# MAIN LOOP
# -----------------------------
while True:
    frames = {}
    density = {}
    ambulance_lane = None

    for lane, cap in lanes.items():
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
        vehicles, ambulance = detect_vehicles(frame)
        density[lane] = vehicles
        frames[lane] = frame
        if ambulance:
            ambulance_lane = lane
        # overlay vehicle count
        cv2.putText(frame, f"Vehicles: {vehicles}", (5, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREEN, 1)

    if len(density) == 0:
        print("All videos finished or no frames available. Exiting...")
        break

    active_lane = choose_active_lane(density, ambulance_lane)
    update_signals(active_lane)

    # overlay signal status
    for lane, frame in frames.items():
        color = GREEN if signal_state[lane] == "GREEN" else RED
        cv2.putText(frame, signal_state[lane], (200, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    # -----------------------------
    # COMBINE ALL FRAMES INTO SINGLE WINDOW
    # -----------------------------
    top_row = cv2.hconcat([frames.get("Lane 1", np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)),
                           frames.get("Lane 2", np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8))])
    bottom_row = cv2.hconcat([frames.get("Lane 3", np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)),
                              frames.get("Lane 4", np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8))])
    dashboard = cv2.vconcat([top_row, bottom_row])

    cv2.putText(dashboard, f"Green Signal: {active_lane}", (200, 500),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

    cv2.imshow("Smart Traffic Dashboard", dashboard)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    time.sleep(DISPLAY_FPS)

# -----------------------------
# CLEANUP
# -----------------------------
for cap in lanes.values():
    cap.release()
cv2.destroyAllWindows()
print("Simulation ended.")