import os
import csv
import time
import threading
from datetime import datetime
from collections import deque

import bz2
import numpy as np
import cv2
import dlib
from imutils import face_utils
from keras.preprocessing.image import img_to_array
from keras.models import load_model

# ---------- Paths ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.join(BASE_DIR, "Code")
LOG_DIR = os.path.join(BASE_DIR, "logs")
os.makedirs(LOG_DIR, exist_ok=True)

MODEL_NAME = "_mini_XCEPTION.102-0.66.hdf5"
MODEL_PATHS = [
    os.path.join(CODE_DIR, MODEL_NAME),
    os.path.join(BASE_DIR, MODEL_NAME),
]

PREDICTOR_DAT = os.path.join(CODE_DIR, "shape_predictor_68_face_landmarks.dat")
PREDICTOR_BZ2 = os.path.join(CODE_DIR, "shape_predictor_68_face_landmarks.dat.bz2")

# ---------- Helpers ----------

def resolve_first_existing(paths):
    for p in paths:
        if os.path.exists(p):
            return p
    return None


def ensure_shape_predictor(dat_path, bz2_path):
    if os.path.exists(dat_path):
        return dat_path
    if os.path.exists(bz2_path):
        with bz2.open(bz2_path, 'rb') as f_in, open(dat_path, 'wb') as f_out:
            f_out.write(f_in.read())
        return dat_path
    raise FileNotFoundError("shape predictor not found")


# ---------- Models ----------
MODEL_PATH = resolve_first_existing(MODEL_PATHS)
if MODEL_PATH is None:
    raise FileNotFoundError(f"Could not find '{MODEL_NAME}' in {MODEL_PATHS}")

PREDICTOR_PATH = ensure_shape_predictor(PREDICTOR_DAT, PREDICTOR_BZ2)

detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(PREDICTOR_PATH)
emotion_classifier = load_model(MODEL_PATH, compile=False)

EMOTIONS = ["angry", "disgust", "scared", "happy", "sad", "surprised", "neutral"]

# ---------- Stress computation ----------
# Keep bounded history to avoid unbounded growth
points_history = deque(maxlen=300)  # ~10s if 30 FPS
history_lock = threading.Lock()
last_log_time = 0.0

# Exponential moving average for smoothing
ema_stress = 0.0
ema_alpha = 0.15  # higher -> more reactive, lower -> smoother


def eyebrow_distance(leye, reye):
    return float(np.linalg.norm(leye - reye))


def normalize_values(points_series, current_disp):
    # Use robust stats and relative deviation to reduce sensitivity to distance/scale
    if len(points_series) < 10:
        return 0.0, "low"
    series = np.array(points_series, dtype=np.float32)
    median = float(np.median(series))
    mad = float(np.median(np.abs(series - median))) + 1e-6  # robust scale

    # Relative deviation (higher -> more change -> potentially higher stress)
    rel_dev = abs(current_disp - median) / (mad * 6.0)  # 6 ~ conservative spread
    rel_dev = float(np.clip(rel_dev, 0.0, 1.0))

    # Map to stress score [0,1] monotonically with smoothing later
    stress = rel_dev

    # Levels after smoothing will be decided later; here keep simple thresholds
    if stress >= 0.7:
        level = "high"
    elif stress >= 0.4:
        level = "medium"
    else:
        level = "low"
    return stress, level


def emotion_finder(face_rect, gray_frame):
    x, y, w, h = face_utils.rect_to_bb(face_rect)
    x, y = max(0, x), max(0, y)
    roi = gray_frame[y:y+h, x:x+w]
    if roi.size == 0:
        return "neutral"
    roi = cv2.resize(roi, (64, 64))
    roi = roi.astype("float32") / 255.0
    roi = img_to_array(roi)
    roi = np.expand_dims(roi, axis=0)
    preds = emotion_classifier.predict(roi, verbose=0)[0]
    return EMOTIONS[int(np.argmax(preds))]


# ---------- Video generator ----------
from flask import Flask, render_template, Response, jsonify, request

app = Flask(__name__)

# CSV logging
CSV_PATH = os.path.join(LOG_DIR, "sessions.csv")
if not os.path.exists(CSV_PATH):
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "stress_score", "level", "emotion"])  # header


class CaptureManager:
    """Background camera capture to avoid stream on/off flicker."""
    def __init__(self):
        self.cap = None
        self.lock = threading.Lock()
        self.thread = None
        self.running = False
        self.latest = None
        self.last_ok = 0.0
        # Prefer MediaFoundation on Windows; avoids some DirectShow issues
        self.trials = [
            (0, cv2.CAP_MSMF), (1, cv2.CAP_MSMF),
            (0, 0), (1, 0),
        ]

    def _open(self):
        # Try backends/indices
        for idx, backend in self.trials:
            try:
                c = cv2.VideoCapture(idx, backend) if backend else cv2.VideoCapture(idx)
                if c is None or not c.isOpened():
                    if c is not None:
                        c.release()
                    continue
                c.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                c.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                c.set(cv2.CAP_PROP_FPS, 30)
                # Some webcams/drivers misbehave with forced exposure settings; keep defaults
                # c.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
                # c.set(cv2.CAP_PROP_EXPOSURE, -5)
                self.cap = c
                return True
            except Exception:
                try:
                    if c is not None:
                        c.release()
                except Exception:
                    pass
        return False

    def start(self):
        if self.running:
            return
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass

    def _loop(self):
        backoff = 0.1
        while self.running:
            if self.cap is None or not self.cap.isOpened():
                if not self._open():
                    time.sleep(min(2.0, backoff))
                    backoff = min(2.0, backoff * 1.5)
                    continue
                backoff = 0.1
            ok, frame = self.cap.read()
            if not ok or frame is None:
                # Trigger reopen on next iteration
                try:
                    self.cap.release()
                except Exception:
                    pass
                self.cap = None
                time.sleep(0.05)
                continue
            with self.lock:
                self.latest = frame
                self.last_ok = time.time()
            # Light FPS cap to reduce CPU, but keep it responsive
            time.sleep(1.0 / 30.0)

    def get_frame(self):
        with self.lock:
            return None if self.latest is None else self.latest.copy()


# Start capture manager
cap_manager = CaptureManager()
cap_manager.start()


def log_row(stress_score, level, emotion):
    with open(CSV_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([datetime.utcnow().isoformat(), f"{stress_score:.3f}", level, emotion])


# Background capture manager replaces manual open_camera/locks


def gen_frames():
    # If camera is not ready, show a static message until background thread warms up
    warmup_deadline = time.time() + 5.0
    while cap_manager.get_frame() is None:
        # Avoid waiting forever; show a static frame and let the loop try
        if time.time() > warmup_deadline:
            break
        img = np.zeros((300, 500, 3), dtype=np.uint8)
        cv2.putText(img, "Waiting for camera...", (30, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
        ret, buffer = cv2.imencode('.jpg', img)
        if ret:
            yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        time.sleep(0.25)

    last_good_frame = None
    last_emit = 0.0
    idle_counter = 0

    while True:
        frame = cap_manager.get_frame()
        if frame is None:
            # If capture thread lost the device, sleep briefly but keep serving last good
            idle_counter += 1
            if last_good_frame is not None and (idle_counter % 5 == 0):
                ret, buffer = cv2.imencode('.jpg', last_good_frame)
                if ret:
                    yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            time.sleep(0.05)
            continue
        idle_counter = 0

        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        detections = detector(gray, 1)  # upsample once to improve face detection
        stress_level = "low"
        stress_score = 0.0
        emotion = "neutral"
        stress_label = "not stressed"

        # Default color
        color = (255, 255, 255)

        for d in detections:
            # Map emotion to stressed/not-stressed similar to eyebrow_detection.py
            emotion = emotion_finder(d, gray)
            if emotion in ["scared", "sad", "angry", "disgust"]:
                stress_label = "stressed"
            else:
                stress_label = "not stressed"

            shape = predictor(gray, d)
            shape = face_utils.shape_to_np(shape)
            (lBegin, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eyebrow"]
            (rBegin, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eyebrow"]
            leyebrow = shape[lBegin:lEnd]
            reyebrow = shape[rBegin:rEnd]

            # draw
            cv2.drawContours(frame, [cv2.convexHull(leyebrow)], -1, (0, 255, 0), 1)
            cv2.drawContours(frame, [cv2.convexHull(reyebrow)], -1, (0, 255, 0), 1)

            # Use normalized inter-brow distance divided by face width for scale invariance
            x, y, w, h = face_utils.rect_to_bb(d)
            face_width = max(1.0, float(w))
            distq = eyebrow_distance(leyebrow[-1], reyebrow[0]) / face_width

            with history_lock:
                points_history.append(distq)
                raw_stress, raw_level = normalize_values(points_history, distq)
                # Smooth stress score to avoid jitter
                global ema_stress
                ema_stress = (1 - ema_alpha) * ema_stress + ema_alpha * raw_stress
                stress_score = float(ema_stress)
                # Re-derive level from smoothed score
                if stress_score >= 0.7:
                    stress_level = "high"
                elif stress_score >= 0.4:
                    stress_level = "medium"
                else:
                    stress_level = "low"

            # overlay text
            color = (0, 200, 0) if stress_level == "low" else ((0, 165, 255) if stress_level == "medium" else (0, 0, 255))
            cv2.putText(frame, f"Stress: {int(stress_score*100)}% ({stress_level})", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.putText(frame, f"State: {stress_label}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            break  # first face only

        # draw a border reflecting state
        if stress_level == "high":
            border = (0, 0, 255)
        elif stress_level == "medium":
            border = (0, 165, 255)
        else:
            border = (0, 200, 0)
        cv2.rectangle(frame, (0, 0), (frame.shape[1]-1, frame.shape[0]-1), border, 3)

        # Encode JPEG
        ret, buffer = cv2.imencode('.jpg', frame)
        if not ret:
            continue
        frame_bytes = buffer.tobytes()
        last_good_frame = frame
        last_emit = time.time()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

        # Log once per second max without writing multiple rows for the same second
        global last_log_time
        now = time.time()
        if now - last_log_time >= 1.0:
            log_row(stress_score, stress_level, emotion)
            last_log_time = now


@app.route('/')
def index():
    # Home page
    return render_template('home.html')


@app.route('/session')
def session_page():
    # 30s live session page
    return render_template('session.html')


@app.route('/result')
def result_page():
    # Read level/score from query (fallback to current status)
    level = request.args.get('level')
    try:
        score = float(request.args.get('score')) if request.args.get('score') is not None else None
    except Exception:
        score = None
    # Use smoothed score if missing
    if level is None or score is None:
        with history_lock:
            global ema_stress
            score = float(ema_stress)
            if score >= 0.7:
                level = 'high'
            elif score >= 0.4:
                level = 'medium'
            else:
                level = 'low'
    tips = recommendations(level)
    return render_template('result.html', level=level, score=score, tips=tips)


@app.route('/exercise')
def exercise_page():
    # Always base exercises on smoothed latest level
    with history_lock:
        s = float(ema_stress)
    if s >= 0.7:
        lvl = 'high'
    elif s >= 0.4:
        lvl = 'medium'
    else:
        lvl = 'low'
    tips = recommendations(lvl)
    # Provide a default timer in seconds (front-end can control)
    return render_template('exercise.html', level=lvl, tips=tips, score=s)


@app.route('/video')
def video():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/status')
def status():
    # Provide current recommendation based on smoothed score
    with history_lock:
        score = float(ema_stress)
        if score >= 0.7:
            level = 'high'
        elif score >= 0.4:
            level = 'medium'
        else:
            level = 'low'
    tips = recommendations(level)
    return jsonify({"level": level, "tips": tips, "score": score})


def recommendations(level: str):
    if level == "high":
        return [
            "Box breathing: 4s inhale, 4s hold, 4s exhale, 4s hold × 4 cycles",
            "Progressive muscle relaxation: tense/release shoulders, jaw, hands",
            "Grounding 5-4-3-2-1: senses scan for 2 minutes"
        ]
    if level == "medium":
        return [
            "Guided breathing: 4s inhale, 6s exhale × 2 minutes",
            "Short walk/stretch for 2 minutes",
            "Reframe: write 1 worry, 1 action next"
        ]
    return [
        "Maintain: 4s inhale, 4s exhale × 1 minute",
        "Posture check and shoulder roll",
        "Gratitude note: 1 thing going well"
    ]


@app.route('/start-breathing', methods=['POST'])
def start_breathing():
    # For extensibility; front-end handles the timer
    return jsonify({"ok": True})


import atexit
import signal

def _shutdown(*_args, **_kwargs):
    try:
        cap_manager.stop()
    except Exception:
        pass

# Stop camera only when the process exits, not after each request
atexit.register(_shutdown)
try:
    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)
except Exception:
    pass


if __name__ == '__main__':
    # Run: python app.py, then open http://localhost:5000
    # use_reloader=False prevents double-spawn that can clash with camera
    # threaded=True keeps the MJPEG stream responsive while handling other requests
    app.run(host='0.0.0.0', port=5000, debug=True, use_reloader=False, threaded=True)