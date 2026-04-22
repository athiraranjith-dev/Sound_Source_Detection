# %%
# Distance Estimation - Fixed and Stabilized Version

# %%
# pip install ultralytics opencv-python sounddevice scipy numpy
# pip install --upgrade numpy scipy ultralytics opencv-python

# %%
# 1. Library Imports and Environment Setup

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import cv2
import numpy as np
import sounddevice as sd
from scipy.signal import correlate
import queue
import math
import time
from ultralytics import YOLO
from collections import deque

# %%
# 2. Intelligent Microphone Selection Logic

def find_working_input_device(prefer_headset=True, fs=16000):
    devices = sd.query_devices()
    hostapis = sd.query_hostapis()

    candidates = []

    for idx, d in enumerate(devices):
        if d["max_input_channels"] <= 0:
            continue

        hostapi_name = hostapis[d["hostapi"]]["name"].lower()

        # ✅ skip unstable host API
        if "wdm-ks" in hostapi_name:
            continue

        name = d["name"].lower()

        score = 0
        if prefer_headset and "headset" in name:
            score += 100
        if "hands-free" in name:
            score += 50
        if "microphone array" in name or "realtek" in name:
            score += 60
        if "microphone" in name:
            score += 20

        # ✅ prefer WASAPI > MME > DirectSound
        if "wasapi" in hostapi_name:
            score += 30
        elif "mme" in hostapi_name:
            score += 20
        elif "directsound" in hostapi_name:
            score += 10

        candidates.append((score, idx, d, hostapi_name))

    candidates.sort(reverse=True, key=lambda x: x[0])

    for score, idx, d, hostapi_name in candidates:
        for ch in [1, 2]:
            if d["max_input_channels"] < ch:
                continue
            try:
                sd.check_input_settings(device=idx, channels=ch, samplerate=fs)
                print(f"✅ Using input device {idx}: {d['name']} [{hostapi_name}] ch={ch}")
                return idx, ch, d["name"]
            except Exception:
                continue

    raise RuntimeError("No working microphone input device found (non-WDM-KS).")

# %%
# 3. Global Configuration and Performance Thresholds

CAM_INDEX = 0

# Audio
SAMPLE_RATE = 16000
BLOCK_SIZE = 512
CHANNELS = None   # will be auto-set based on mic

# Spatial audio params (used only if CHANNELS=2)
C = 343.0
MIC_DISTANCE = 0.18  # meters (approx laptop stereo mic spacing)

# Thresholds
MIN_DB_FOR_SPEECH = -50.0   # tune for your room
PITCH_MIN, PITCH_MAX = 50, 500

# Dynamic noise floor (adaptive speech detection)
NOISE_ALPHA = 0.05         # Slower adaptation for more stability (was 0.1)
SPEECH_MARGIN_DB = 8.0     # Increased margin for better speech detection (was 5.0)

# Candidate selection
CANDIDATE_RELOCK_EVERY_N_FRAMES = 60  # refresh candidate ID occasionally
MIN_BOX_AREA = 5000  # ignore tiny detections

# Enhanced Smoothing for Stability
DB_SMOOTH_ALPHA = 0.3          # Reduced for more stability (was 0.7)
ANGLE_SMOOTH_ALPHA = 0.4       # Reduced for smoother angle tracking (was 0.7)
PITCH_SMOOTH_ALPHA = 0.3       # Reduced for stable pitch (was 0.5)
DISTANCE_SMOOTH_ALPHA = 0.2    # NEW: Heavy smoothing for distance

# Pitch matching
PITCH_TOLERANCE = 50.0         # Hz: Tighter tolerance (was 60.0)
CALIBRATION_FRAMES = 250       # More frames for better profile (was 200)
SMOOTHING_WINDOW = 12          # Larger window for identity stability (was 8)

# Distance calibration
CALIB_DIST = 0.5  # Meters (How far candidate is during calibration)

# Audio queue
audio_q = queue.Queue()

# %%
# 4. Real-time Audio Buffer Management

def audio_callback(indata, frames, time_info, status):
    if status:
        print("Audio status:", status)
    audio_q.put(indata.copy())

# %%
# 5. Audio Analytics: Volume, Pitch, and Direction

def compute_rms_db(x: np.ndarray):
    """Compute RMS and dB with noise floor"""
    rms = np.sqrt(np.mean(x**2) + 1e-12)
    db = 20 * np.log10(rms + 1e-12)
    return float(rms), float(db)


def estimate_pitch_autocorr(x, fs):
    """
    Pitch estimation using autocorrelation.
    Returns F0 in Hz or None.
    """
    x = x - np.mean(x)
    corr = correlate(x, x, mode="full")
    corr = corr[len(corr) // 2:]

    d = np.diff(corr)
    start = np.where(d > 0)[0]
    if len(start) == 0:
        return None

    start = start[0]
    peak = np.argmax(corr[start:]) + start
    if peak <= 0:
        return None

    f0 = fs / peak
    if PITCH_MIN <= f0 <= PITCH_MAX:
        return float(f0)
    return None


def gcc_phat(sig, refsig, fs=1, max_tau=None, interp=16):
    """
    GCC-PHAT time delay estimation.
    Returns tau (seconds).
    """
    n = sig.shape[0] + refsig.shape[0]
    SIG = np.fft.rfft(sig, n=n)
    REFSIG = np.fft.rfft(refsig, n=n)

    R = SIG * np.conj(REFSIG)
    denom = np.abs(R)
    denom[denom < 1e-12] = 1e-12
    R /= denom

    cc = np.fft.irfft(R, n=interp * n)

    max_shift = int(interp * n / 2)
    if max_tau:
        max_shift = min(int(interp * fs * max_tau), max_shift)

    cc = np.concatenate((cc[-max_shift:], cc[: max_shift + 1]))
    shift = int(np.argmax(np.abs(cc)) - max_shift)
    tau = shift / float(interp * fs)
    return tau


def estimate_direction_stereo(left, right, fs):
    """
    Returns DOA angle in degrees: -90..+90
    Negative ~ left, Positive ~ right.
    """
    max_tau = MIC_DISTANCE / C
    tau = gcc_phat(left, right, fs=fs, max_tau=max_tau)

    val = tau * C / MIC_DISTANCE
    val = float(np.clip(val, -1.0, 1.0))
    theta = math.degrees(math.asin(val))
    return float(theta)


def smooth(prev, new, alpha):
    """Exponential moving average smoothing"""
    if new is None:
        return prev
    if prev is None:
        return new
    return (1 - alpha) * prev + alpha * new


def median_filter(buffer, new_value):
    """
    Rolling median filter for extreme outlier rejection.
    More stable than simple smoothing.
    """
    if new_value is not None:
        buffer.append(new_value)
    if len(buffer) == 0:
        return None
    return float(np.median(buffer))

# %%
# 6. Visual Analytics: Tracking the Interview Candidate

def pick_candidate_id(boxes, frame_w, frame_h):
    """
    Pick the candidate as the largest 'person' bounding box.
    Returns candidate track_id or None.
    """
    best_area = -1
    candidate_id = None

    for b in boxes:
        if b.id is None:
            continue

        track_id = int(b.id.item())
        x1, y1, x2, y2 = map(int, b.xyxy[0].cpu().numpy().tolist())
        area = (x2 - x1) * (y2 - y1)

        if area < MIN_BOX_AREA:
            continue

        # Prefer largest box
        if area > best_area:
            best_area = area
            candidate_id = track_id

    return candidate_id


def estimate_direction_from_video(x1, x2, frame_w, max_angle=60.0):
    """
    Convert candidate box center position into an angle.
    Left side -> negative, Right side -> positive.
    """
    cx = (x1 + x2) / 2.0
    norm = (cx - frame_w / 2.0) / (frame_w / 2.0)  # -1..+1
    norm = float(np.clip(norm, -1.0, 1.0))
    return -norm * max_angle   # degrees

# %%
# 7. Main Execution Loop: Audio-Visual Fusion

def main():
    model = YOLO("yolov8n.pt")  # auto-downloads on first run

    cap = cv2.VideoCapture(CAM_INDEX)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    # Candidate lock
    candidate_id = None
    frame_count = 0
    calibrated = False
    
    # Raw data buffers (for calibration - use unsmoothed values)
    candidate_pitch_profile = []
    candidate_base_f0 = None
    
    # Identity tracking
    identity_buffer = []
    
    # Raw measurements (from sensors)
    last_db_raw = None
    last_pitch_raw = None
    last_angle_raw = None
    video_angle_raw = None
    
    # Smoothed analytics (for display and logic)
    db_sm = None
    pitch_sm = None
    angle_sm = None
    video_angle_sm = None
    distance_sm = None
    
    # Median filter buffers for extra stability
    db_buffer = deque(maxlen=5)
    pitch_buffer = deque(maxlen=5)
    distance_buffer = deque(maxlen=8)  # Longer buffer for distance
    
    # Noise floor tracking
    noise_floor_db = None
    
    # Distance estimation
    ref_db = None
    estimated_dist = 0.0

    DEVICE_INDEX, CHANNELS, DEVICE_NAME = find_working_input_device(prefer_headset=True, fs=SAMPLE_RATE)
    print("\n🎙️ Selected Mic:", DEVICE_NAME)
    print("🔢 Device Index:", DEVICE_INDEX)
    print("🎚️ CHANNELS:", CHANNELS, "\n")
    
    # Audio stream
    stream = sd.InputStream(
        device=DEVICE_INDEX,
        samplerate=SAMPLE_RATE,
        blocksize=BLOCK_SIZE,
        channels=CHANNELS,
        dtype="float32",
        callback=audio_callback,
    )

    print("✅ Candidate-only Interview Sound Source Detector Started (STABLE)")
    print("➡️ Press 'q' to quit | Press 'r' to reset calibration\n")

    with stream:
        while True:
            # --- 1. DATA ACQUISITION ---
            ret, frame = cap.read()
            if not ret:
                break
            frame_count += 1
            h, w = frame.shape[:2]

            # --- 2. ANALYTICS & STATE CALCULATION ---
            
            # A. Audio Processing (Get raw values)
            while not audio_q.empty():
                indata = audio_q.get()
                sig = indata[:, 0] if CHANNELS == 1 else 0.5 * (indata[:, 0] + indata[:, 1])
                _, last_db_raw = compute_rms_db(sig)
                last_pitch_raw = estimate_pitch_autocorr(sig, SAMPLE_RATE)
                last_angle_raw = estimate_direction_stereo(indata[:, 0], indata[:, 1], SAMPLE_RATE) if CHANNELS == 2 else None

            # B. Apply median filtering first (removes outliers)
            db_median = median_filter(db_buffer, last_db_raw)
            pitch_median = median_filter(pitch_buffer, last_pitch_raw)
            
            # C. Then apply exponential smoothing (for temporal stability)
            db_sm = smooth(db_sm, db_median, DB_SMOOTH_ALPHA)
            pitch_sm = smooth(pitch_sm, pitch_median, PITCH_SMOOTH_ALPHA)
            angle_sm = smooth(angle_sm, last_angle_raw, ANGLE_SMOOTH_ALPHA)

            # D. Update noise floor during silence
            # Determine if sound is present (initial check)
            threshold = (noise_floor_db + SPEECH_MARGIN_DB) if noise_floor_db is not None else MIN_DB_FOR_SPEECH
            is_sound_initial = (db_sm is not None and pitch_sm is not None and db_sm > threshold)
            
            # Update noise floor only when silent
            if not is_sound_initial and db_sm is not None:
                noise_floor_db = smooth(noise_floor_db, db_sm, NOISE_ALPHA)
            
            # Recalculate is_sound with updated noise floor
            threshold = (noise_floor_db + SPEECH_MARGIN_DB) if noise_floor_db is not None else MIN_DB_FOR_SPEECH
            is_sound = (db_sm is not None and pitch_sm is not None and db_sm > threshold)

            # E. Visual Tracking
            results = model.track(frame, persist=True, verbose=False, classes=[0])
            boxes = results[0].boxes if results and results[0].boxes is not None else None
            
            if boxes:
                if candidate_id is None or (frame_count % CANDIDATE_RELOCK_EVERY_N_FRAMES == 0):
                    candidate_id = pick_candidate_id(boxes, w, h)
                
                # Update specific candidate telemetry
                for b in boxes:
                    if b.id and int(b.id.item()) == candidate_id:
                        x1, y1, x2, y2 = map(int, b.xyxy[0].cpu().numpy().tolist())
                        video_angle_raw = estimate_direction_from_video(x1, x2, w)
                        break

            # F. Smooth video angle
            video_angle_sm = smooth(video_angle_sm, video_angle_raw, ANGLE_SMOOTH_ALPHA)

            # G. Identity Resolution & Distance Calculation
            current_identity = "SILENT"
            
            if is_sound:
                if not calibrated:
                    # Use RAW pitch for calibration (not smoothed)
                    if last_pitch_raw is not None:
                        candidate_pitch_profile.append(last_pitch_raw)
                    current_identity = "CALIBRATING..."
                    
                    if len(candidate_pitch_profile) >= CALIBRATION_FRAMES:
                        # Use median for robust baseline
                        candidate_base_f0 = np.median(candidate_pitch_profile)
                        calibrated = True
                        # Capture reference volume (use smoothed for stability)
                        ref_db = db_sm
                        print(f"✅ Calibration complete! Base F0: {candidate_base_f0:.1f} Hz, Ref dB: {ref_db:.1f}")
                else:
                    # Check pitch match with octave error correction
                    diff = abs(pitch_sm - candidate_base_f0)
                    
                    # Standard match OR octave errors
                    is_direct_match = diff < PITCH_TOLERANCE
                    is_octave_low = abs((pitch_sm * 2) - candidate_base_f0) < PITCH_TOLERANCE
                    is_octave_high = abs((pitch_sm * 0.5) - candidate_base_f0) < PITCH_TOLERANCE
        
                    match = is_direct_match or is_octave_low or is_octave_high
                    
                    identity_buffer.append("CANDIDATE" if match else "NON-CANDIDATE")
                    if len(identity_buffer) > SMOOTHING_WINDOW:
                        identity_buffer.pop(0)
                    current_identity = max(set(identity_buffer), key=identity_buffer.count)
                    
                    # Distance Calculation (CORRECTED FORMULA)
                    if current_identity == "CANDIDATE" and ref_db is not None and db_sm is not None:
                        # Inverse square law: dB decreases as distance increases
                        db_diff = ref_db - db_sm  # Positive when moving away
                        ratio = 10 ** (db_diff / 20)  # Linear amplitude ratio
                        estimated_dist_raw = CALIB_DIST * ratio
                        
                        # Clip to reasonable range
                        estimated_dist_raw = np.clip(estimated_dist_raw, 0.2, 5.0)
                        
                        # Apply heavy smoothing via median + exponential
                        estimated_dist_median = median_filter(distance_buffer, estimated_dist_raw)
                        distance_sm = smooth(distance_sm, estimated_dist_median, DISTANCE_SMOOTH_ALPHA)

            # --- 3. RENDERING (UI) ---
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (380, 300), (30, 30, 30), -1)
            frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)

            # Header & Audio Section
            cv2.putText(frame, "SYSTEM MONITOR v2.0 STABLE", (20, 30), 2, 0.4, (150, 150, 150), 1)
            cv2.putText(frame, "AUDIO ANALYTICS", (20, 55), 2, 0.6, (0, 255, 0), 2)
            
            # Volume Bar (with noise floor indicator)
            vol_w = int(np.clip((db_sm + 60) * 2.5, 0, 150)) if db_sm else 0
            cv2.putText(frame, "VOL", (20, 85), 2, 0.5, (255, 255, 255), 1)
            cv2.rectangle(frame, (70, 73), (220, 85), (50, 50, 50), -1)
            cv2.rectangle(frame, (70, 73), (70 + vol_w, 85), (0, 255, 0), -1)
            
            # Show noise floor marker
            if noise_floor_db is not None:
                noise_marker_x = int(70 + np.clip((noise_floor_db + 60) * 2.5, 0, 150))
                cv2.line(frame, (noise_marker_x, 70), (noise_marker_x, 88), (255, 255, 0), 2)

            # Pitch Readout (Hz)
            pitch_str = f"{int(pitch_sm)} Hz" if (pitch_sm and is_sound) else "---"
            cv2.putText(frame, f"PITCH: {pitch_str}", (20, 115), 2, 0.5, (255, 255, 255), 1)
            
            # Pitch difference from baseline
            if calibrated and pitch_sm:
                diff = abs(pitch_sm - candidate_base_f0)
                cv2.putText(frame, f"P-DIFF: {int(diff)} Hz", (20, 265), 2, 0.4, (200, 200, 200), 1)

            # Spatial Angle Readout
            angle_str = f"{video_angle_sm:+.1f} deg" if video_angle_sm is not None else "---"
            cv2.putText(frame, f"ANGLE: {angle_str}", (20, 140), 2, 0.5, (0, 255, 255), 1)

            # Distance Readout
            if calibrated and distance_sm is not None:
                dist_str = f"{distance_sm:.2f} m"
                dist_color = (255, 150, 0)
            else:
                dist_str = "CALIBRATING..." if not calibrated else "---"
                dist_color = (0, 255, 255)
            cv2.putText(frame, f"DISTANCE: {dist_str}", (20, 165), 2, 0.5, dist_color, 1)

            # Status LED & Identity
            led_color = (0, 255, 0) if current_identity == "CANDIDATE" else (0, 0, 255)
            if current_identity == "SILENT":
                led_color = (150, 150, 150)
            if current_identity == "CALIBRATING...":
                led_color = (0, 255, 255)
            
            cv2.circle(frame, (30, 195), 7, led_color, -1)
            cv2.putText(frame, f"STATUS: {current_identity}", (50, 200), 2, 0.5, (255, 255, 255), 1)

            # Calibration Progress Bar
            if not calibrated:
                prog = len(candidate_pitch_profile) / CALIBRATION_FRAMES
                cv2.putText(frame, "VOICE CALIBRATION", (20, 225), 2, 0.4, (0, 255, 255), 1)
                cv2.rectangle(frame, (20, 235), (360, 242), (50, 50, 50), -1)
                cv2.rectangle(frame, (20, 235), (20 + int(340 * prog), 242), (0, 255, 255), -1)
                cv2.putText(frame, f"{int(prog * 100)}%", (310, 258), 2, 0.4, (0, 255, 255), 1)

            # Debug Info
            noise_str = f"{noise_floor_db:.1f}" if noise_floor_db else "---"
            cv2.putText(frame, f"NOISE FLOOR: {noise_str} dB", (20, 285), 2, 0.35, (150, 150, 150), 1)

            # Candidate Bounding Box & Label
            if boxes is not None and candidate_id is not None:
                for b in boxes:
                    if b.id is not None and int(b.id.item()) == candidate_id:
                        x1, y1, x2, y2 = map(int, b.xyxy[0].cpu().numpy().tolist())
                        
                        # Determine Box Color
                        if current_identity == "CANDIDATE":
                            box_color = (0, 255, 0)
                        elif current_identity == "NON-CANDIDATE":
                            box_color = (0, 0, 255)
                        elif current_identity == "CALIBRATING...":
                            box_color = (0, 255, 255)
                        else:
                            box_color = (255, 255, 255)  # Silent
                        
                        # Corner brackets
                        l = 25
                        cv2.line(frame, (x1, y1), (x1 + l, y1), box_color, 3)
                        cv2.line(frame, (x1, y1), (x1, y1 + l), box_color, 3)
                        cv2.line(frame, (x2, y1), (x2 - l, y1), box_color, 3)
                        cv2.line(frame, (x2, y1), (x2, y1 + l), box_color, 3)
                        cv2.line(frame, (x1, y2), (x1 + l, y2), box_color, 3)
                        cv2.line(frame, (x1, y2), (x1, y2 + l), box_color, 3)
                        cv2.line(frame, (x2, y2), (x2 - l, y2), box_color, 3)
                        cv2.line(frame, (x2, y2), (x2, y2 - l), box_color, 3)
                        
                        # Label
                        label = f"ID:{candidate_id} | {current_identity}"
                        if distance_sm and current_identity == "CANDIDATE":
                            label += f" | {distance_sm:.2f}m"
                        
                        label_w = len(label) * 10
                        cv2.rectangle(frame, (x1, y1 - 28), (x1 + label_w, y1), box_color, -1)
                        cv2.putText(frame, label, (x1 + 5, y1 - 8), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)

            # Show frame
            cv2.imshow("Candidate-only Interview Sound Source Detector", frame)

            # Keyboard controls
            key = cv2.waitKey(1)
            if key & 0xFF == ord("q"):
                break
            elif key == ord('r'):
                print("🔄 Resetting Voice Profile...")
                calibrated = False
                candidate_pitch_profile = []
                candidate_base_f0 = None
                identity_buffer = []
                ref_db = None
                distance_sm = None
                distance_buffer.clear()
                print("✅ Reset complete. Recalibrating...")

    cap.release()
    cv2.destroyAllWindows()
    print("✅ Stopped cleanly.")


if __name__ == "__main__":
    main()



