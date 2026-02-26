import cv2
import time
import numpy as np
import mediapipe as mp
import serial
import serial.tools.list_ports
import math

# === Tunables ===
CAM_INDEX = 0
TARGET_W, TARGET_H = 1280, 720
MAX_NUM_HANDS = 1
MIN_DET_CONF = 0.6
MIN_TRACK_CONF = 0.5
BAUD = 9600
SEND_EVERY_MS = 20
CHANGE_THRESHOLD = 3
MAX_PWM = 200
SATURATION_PERCENT = 50

# === Contrast / tone tunables ===
APPLY_TO_SAMPLE = False      # False = only for display; True = affect sampling too
USE_CLAHE = True             # Adaptive local contrast (recommended)
CLAHE_CLIP = 6.0             # 2.0–4.0 is typical
CLAHE_TILE = 8               # Tile grid size (8 or 12)

USE_GAMMA = True             # Mid-tone lift
GAMMA = 0.7                  # <1.0 brightens mids; try 0.85–0.95

USE_UNSHARP = True           # Edge contrast (crispness)
UNSHARP_AMOUNT = 1.0         # 0.4–0.8 is subtle; >1 is strong
UNSHARP_SIGMA = 1.0          # Gaussian sigma for blur in unsharp

# Optional simple global contrast (linear). Usually leave off if using CLAHE.
USE_LINEAR_CONTRAST = False
LINEAR_ALPHA = 1.8           # Contrast multiplier (1.0 = no change)
LINEAR_BETA  = 0             # Brightness offset (-50..+50)

CONTRAST_LEVEL = 1.0   # try 3.0 if you want "ugly", 1.2–1.5 for subtle


class SerialHandler:
    def __init__(self, baud=BAUD):
        self.ser = None
        self.baud = baud
        self.last_sent = 0.0
        self.last_rgb = (-1, -1, -1)
        self.last_packet_was_zero = False
        self.port = self.pick_port()
        self.open_serial()

    def pick_port(self):
        ports = [p.device for p in serial.tools.list_ports.comports()]
        tty = [p for p in ports if "tty." in p and ("usbmodem" in p or "usbserial" in p)]
        cu  = [p for p in ports if "cu."  in p and ("usbmodem" in p or "usbserial" in p)]
        acm = [p for p in ports if "ACM"  in p]
        com = [p for p in ports if "COM"  in p]
        for bucket in (tty, cu, acm, com):
            if bucket:
                return bucket[0]
        return None

    def open_serial(self):
        if self.port is None:
            print("⚠️ No serial port guessed. Unplug/plug Arduino and try again.")
            return
        try:
            print(f"🔌 Opening serial on {self.port} @ {self.baud}…")
            self.ser = serial.Serial(self.port, self.baud, timeout=1, write_timeout=1)
            time.sleep(2.0)
        except Exception as e:
            print(f"⚠️ Serial open failed: {e}")

    def send_color(self, r, g, b):
        r = max(0, min(MAX_PWM, int(r)))
        g = max(0, min(MAX_PWM, int(g)))
        b = max(0, min(MAX_PWM, int(b)))
        msg = f"{r} {g} {b}\n"
        if self.ser:
            self.ser.write(msg.encode("utf-8"))

class HandTracker:
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_styles  = mp.solutions.drawing_styles
        self.cap = cv2.VideoCapture(CAM_INDEX)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  TARGET_W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, TARGET_H)
        self.cap.set(cv2.CAP_PROP_FPS, 60)
        self.w, self.h = None, None
        self.showSkelliton = True
        self.prev_t, self.fps = time.time(), 0.0

    def contrast_linear(self, frame_bgr, alpha=1.3, beta=0):
        return cv2.convertScaleAbs(frame_bgr, alpha=float(alpha), beta=int(beta))

    def contrast_clahe(self, frame_bgr, clip=3.0, tile=8):
        lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(int(tile), int(tile)))
        l2 = clahe.apply(l)
        lab2 = cv2.merge((l2, a, b))
        return cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)

    def gamma_correct(self, frame_bgr, gamma=0.9):
        g = float(gamma)
        if g <= 0: return frame_bgr
        inv = 1.0 / g
        table = np.array([(i / 255.0) ** inv * 255.0 for i in range(256)], dtype=np.uint8)
        return cv2.LUT(frame_bgr, table)

    def unsharp_mask(self, frame_bgr, amount=0.6, sigma=1.2):
        blurred = cv2.GaussianBlur(frame_bgr, (0, 0), sigmaX=float(sigma))
        # result = frame * (1+amount) + blurred * (-amount)
        return cv2.addWeighted(frame_bgr, 1.0 + float(amount), blurred, -float(amount), 0)

    def high_contrast(self, frame_bgr):
        f = frame_bgr
        if USE_LINEAR_CONTRAST:
            f = self.contrast_linear(f, LINEAR_ALPHA, LINEAR_BETA)
        if USE_CLAHE:
            f = self.contrast_clahe(f, CLAHE_CLIP, CLAHE_TILE)
        if USE_GAMMA:
            f = self.gamma_correct(f, GAMMA)
        if USE_UNSHARP and UNSHARP_AMOUNT > 0:
            f = self.unsharp_mask(f, UNSHARP_AMOUNT, UNSHARP_SIGMA)
        return f

    def sample_rgb_at_uv(self, frame_bgr, u, v, radius=0):
        x = int(round(u * (self.w - 1)))
        y = int(round(v * (self.h - 1)))
        x = max(0, min(self.w - 1, x))
        y = max(0, min(self.h - 1, y))
        if radius <= 0:
            b, g, r = frame_bgr[y, x]
            return int(r), int(g), int(b)
        mask = np.zeros((self.h, self.w), dtype=np.uint8)
        cv2.circle(mask, (x, y), radius, 255, -1)
        mean_bgr = cv2.mean(frame_bgr, mask=mask)[:3]
        r, g, b = mean_bgr[2], mean_bgr[1], mean_bgr[0]
        return int(r), int(g), int(b)

    def draw_dot_px(self, frame_bgr, x, y, radius=6, bgr=(0, 255, 255)):
        x = max(0, min(self.w - 1, int(round(x))))
        y = max(0, min(self.h - 1, int(round(y))))
        cv2.circle(frame_bgr, (x, y), radius, bgr, -1)

    def draw_dot_uv(self, frame_bgr, u, v, radius=6, bgr=(0, 255, 255)):
        x = int(round(u * (self.w - 1)))
        y = int(round(v * (self.h - 1)))
        x = max(0, min(self.w - 1, x))
        y = max(0, min(self.h - 1, y))
        cv2.circle(frame_bgr, (x, y), radius, bgr, -1)

    def end_from_start_and_mid(self, A, B, clamp=True):
        ax, ay = A.x, A.y
        bx, by = B.x, B.y
        cx = 2*bx - ax
        cy = 2*by - ay
        if clamp:
            cx = min(1.0, max(0.0, cx))
            cy = min(1.0, max(0.0, cy))
        return (cx, cy)

    def get_and_draw_point_from_finger(self, frame_bgr, hand_lms, finger_id=8, sample_radius=5, isLeft=False):
        tip = hand_lms.landmark[finger_id]
        nuckleOne = hand_lms.landmark[finger_id-1]
        u, v = self.end_from_start_and_mid(nuckleOne, tip)
        u = max(0.0, min(1.0, u))
        v = max(0.0, min(1.0, v))
        rgb = self.sample_rgb_at_uv(frame_bgr, u, v, radius=sample_radius)
        color = (0, 255, 255) if isLeft else (255, 255, 0)
        self.draw_dot_uv(frame_bgr, u, v, radius=8, bgr=color)
        return u, v, rgb

    def boost_saturation_frame_bgr(self, frame_bgr, sat_percent=SATURATION_PERCENT, val_gain=1.0):
        # sat_percent: 0-100, maps to sat_gain: 0.0-2.0
        sat_gain = np.clip(sat_percent / 50.0, 0.0, 2.0)
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[...,1] = np.clip(hsv[...,1] * float(sat_gain), 0, 255)
        hsv[...,2] = np.clip(hsv[...,2] * float(val_gain), 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    def extreme_contrast(self, frame_bgr):
        # Convert to grayscale intensity
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        # Hard threshold at the mid-point
        _, bw = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

        # Turn back into 3-channel BGR so OpenCV imshow works
        return cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR)

    def adjustable_contrast(self, frame_bgr, alpha=1.0, beta=0):
        """
        alpha > 1.0 = more contrast (1.0 = no change, 2.0 = very strong)
        beta shifts brightness (-100..+100)
        """
        return cv2.convertScaleAbs(frame_bgr, alpha=float(alpha), beta=int(beta))

    def rgb8_to_hsv(self, r, g, b):
        # OpenCV uses H: 0..179, S: 0..255, V: 0..255
        arr = np.uint8([[[b, g, r]]])  # BGR input for cv2
        hsv = cv2.cvtColor(arr, cv2.COLOR_BGR2HSV)[0,0]
        H, S, V = int(hsv[0]), int(hsv[1]), int(hsv[2])
        return H, S, V

def rgb_to_hsv_opencv(r, g, b, normalize=True):
    """
    Convert an RGB color (0–255 each) into HSV using OpenCV's COLOR_BGR2HSV.

    Parameters
    ----------
    r, g, b : int
        RGB values 0–255
    normalize : bool
        If True → return H in degrees [0–360), S,V as floats [0–1]
        If False → return raw OpenCV values (H in 0–179, S,V in 0–255)

    Returns
    -------
    (h, s, v)
    """
    # OpenCV uses BGR order, so flip RGB -> BGR
    bgr_pixel = np.uint8([[[b, g, r]]])  # shape (1,1,3)

    hsv_pixel = cv2.cvtColor(bgr_pixel, cv2.COLOR_BGR2HSV)[0,0]

    h, s, v = hsv_pixel.tolist()

    if normalize:
        h = h * 2                 # 0–179 → 0–360 degrees
        s = s / 255.0             # 0–255 → 0–1
        v = v / 255.0             # 0–255 → 0–1

        h = round(h,3)
        s = round(s,3)
        v = round(v,3)
    return (h, s, v)

def convertHSVTo3Motor(hsv, rgb):
    h, s, v = hsv # unpack the tuple
    r,g,b = rgb

    gamma = amp_bright_weighted(r,g,b)


    theta = math.radians(h)
    m0 = v
    m1 = 0.5 + 0.5 * math.cos(theta)  # maps -1..1 → 0..1
    m2 = 0.5 + 0.5 * math.sin(theta)  # maps -1..1 → 0..1
    m1 = m1 * gamma
    m2 = m2 * gamma

    m0 = round(m0,3)
    m1 = round(m1,3)
    m2 = round(m2,3)    
    return (m0, m1, m2)
    # print(f"{m1:.3f}, {m2:.3f}, {m0:.3f}")

def amp_bright_weighted(r, g, b, p=1.0, gamma=0.85):
    """
    Amplitude 0..1 that pops bright colors, quiets grays.
    p: brightness emphasis (>=1 boosts brights more)
    gamma: tactile gamma (0.8-0.9 feels nice)
    """
    maxc = max(r, g, b)
    minc = min(r, g, b)
    chroma = (maxc - minc) / 255.0           # 0..1 (your metric)
    bright = (maxc / 255.0) ** p             # 0..1, bias toward bright colors
    a = chroma * bright
    return a ** gamma
    
def _rgb_to_lab_pure(r, g, b):
    # sRGB D65 -> XYZ
    R = _srgb_to_linear(r/255.0); G = _srgb_to_linear(g/255.0); B = _srgb_to_linear(b/255.0)
    X = 0.4124564*R + 0.3575761*G + 0.1804375*B
    Y = 0.2126729*R + 0.7151522*G + 0.0721750*B
    Z = 0.0193339*R + 0.1191920*G + 0.9503041*B
    # XYZ -> Lab (D65)
    Xn, Yn, Zn = 0.95047, 1.00000, 1.08883
    def f(t):
        d = 6/29
        return t**(1/3) if t > d**3 else (t/(3*d*d) + 4/29)
    fx, fy, fz = f(X/Xn), f(Y/Yn), f(Z/Zn)
    L = 116*fy - 16
    a = 500*(fx - fy)
    b2 = 200*(fy - fz)
    return L, a, b2

def _srgb_to_linear(u):
    return u/12.92 if u <= 0.04045 else ((u + 0.055)/1.055) ** 2.4

try:
    import cv2
    _HAS_CV2 = True
except ImportError:
    _HAS_CV2 = False

def rgb_to_lab(r, g, b):
    """Returns standard CIELAB: L* in ~[0..100], a*, b* centered at 0."""
    if _HAS_CV2:
        # OpenCV Lab: L 0..255, a/b 0..255 with +128 offset
        lab = cv2.cvtColor(np.uint8([[[b,g,r]]]), cv2.COLOR_BGR2Lab)[0,0].astype(float)
        L = lab[0] * (100.0/255.0)
        a = lab[1] - 128.0
        b2 = lab[2] - 128.0
        return L, a, b2
    else:
        return _rgb_to_lab_pure(r, g, b)


def smoothstep(e0, e1, x):
    if x <= e0: return 0.0
    if x >= e1: return 1.0
    t = (x - e0)/(e1 - e0)
    return t*t*(3 - 2*t)

def lab_to_3motors(
    L, a, b,
    use_chroma=False,     # set True if you want chroma to boost color amplitude
    C_ref=120.0,          # chroma scaling if use_chroma=True
    L_gate=(8.0, 18.0),   # fade-in on L* so black/shadows are quiet
    gamma_color=0.85,     # tactile gamma for color motors
    gamma_brightness=1.0, # usually 1.0
    C_quiet=3.0,          # silence color if chroma below this (Lab units)
    return_percent=True
):
    """
    Map Lab to three motors:
      - M_L: brightness (from L*)
      - M1,M2: hue via sin/cos of atan2(b,a), amplitude from L* (and optional chroma)
    """
    # Brightness motor (tip)
    ML = max(0.0, min(1.0, (L/100.0) ** gamma_brightness))

    # Hue angle from Lab plane (wrap-free)
    theta = math.atan2(b, a)  # radians, -pi..pi

    # Amplitude for color motors
    gate = smoothstep(L_gate[0], L_gate[1], L)  # kills color in deep shadows
    if use_chroma:
        C = math.hypot(a, b)
        amp = gate * min(1.0, C / C_ref)
        if C < C_quiet:  # avoid random hue when near neutral
            amp = 0.0
    else:
        # If ditching saturation entirely: let L* drive color loudness
        amp = gate * (L/100.0)

    # Non-negative sin/cos encoding
    M1 = amp * (0.5 + 0.5*math.sin(theta))
    M2 = amp * (0.5 + 0.5*math.cos(theta))

    # Vibro gamma
    if gamma_color != 1.0:
        M1 = M1 ** gamma_color
        M2 = M2 ** gamma_color

    if return_percent:
        to_pct = lambda x: int(round(max(0.0, min(1.0, x))*100))
        return to_pct(ML), to_pct(M1), to_pct(M2)
    else:
        clamp = lambda x: max(0.0, min(1.0, x))
        return clamp(ML), clamp(M1), clamp(M2)

# Convenience: RGB -> motors (combines both steps)
def rgb_to_3motors_lab(rgb, **kwargs):
    r,g,b = rgb
    L,a,b2 = rgb_to_lab(r,g,b)
    return lab_to_3motors(L,a,b2, **kwargs)

def main():
    print('starting')

    serial_handler = SerialHandler()
    tracker = HandTracker()
    ema_val = 0.0

    with tracker.mp_hands.Hands(
        model_complexity=1,
        max_num_hands=MAX_NUM_HANDS,
        min_detection_confidence=MIN_DET_CONF,
        min_tracking_confidence=MIN_TRACK_CONF
    ) as hands:

        while True:
            ok, frame_bgr = tracker.cap.read()
            if not ok:
                print("⚠️ No frame from camera.")
                break

            tracker.h, tracker.w = frame_bgr.shape[:2]
            
            # Apply high-contrast pipeline (display; optional: sampling)
            vis_base = tracker.high_contrast(frame_bgr)
            vis = vis_base.copy()

             # Choose which frame to feed into MediaPipe & sampling:
            process_frame = vis_base if APPLY_TO_SAMPLE else frame_bgr

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            frame_rgb.flags.writeable = False
            results = hands.process(frame_rgb)
            frame_rgb.flags.writeable = True
            hands_found = bool(results.multi_hand_landmarks)
            vis = frame_bgr

            if results.multi_hand_landmarks:
                for hand_lms, hand_info in zip(results.multi_hand_landmarks, results.multi_handedness):
                    isLeft = hand_info.classification[0].label == "Left"
                    u, v, rgb8 = tracker.get_and_draw_point_from_finger(vis, hand_lms, finger_id=8, sample_radius=5, isLeft=isLeft)
                    for fid in [12, 16, 20, 4]:
                        tracker.get_and_draw_point_from_finger(vis, hand_lms, finger_id=fid, sample_radius=5, isLeft=isLeft)
                    r, g, b = [min(c, MAX_PWM) for c in rgb8]
                    
                    # print(rgb_to_hsv_opencv(r, g, b))
                    res = rgb_to_3motors_lab((r, g, b))  # your orange
                    print(res, r,g,b)
                    # res = convertHSVTo3Motor(rgb_to_hsv_opencv(r, g, b), (r,g,b))
                    # print(res)
                    # print(tracker.rgb8_to_hsv(r, g, b))


                    now_ms = time.time() * 1000.0
                    diff = max(abs(r - serial_handler.last_rgb[0]), abs(g - serial_handler.last_rgb[1]), abs(b - serial_handler.last_rgb[2]))
                    if serial_handler.ser and (now_ms - serial_handler.last_sent >= SEND_EVERY_MS) and (diff >= CHANGE_THRESHOLD):
                        try:
                            serial_handler.send_color(r, g, b)
                            serial_handler.last_rgb = (r, g, b)
                            serial_handler.last_sent = now_ms
                            serial_handler.last_packet_was_zero = False
                            cv2.putText(vis, f"RGB: {r},{g},{b}", (10, 60),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (50, 230, 50), 2)
                        except Exception:
                            cv2.putText(vis, "Serial ERR", (10, 60),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                    if tracker.showSkelliton:
                        tracker.mp_drawing.draw_landmarks(
                            vis,
                            hand_lms,
                            tracker.mp_hands.HAND_CONNECTIONS,
                            tracker.mp_styles.get_default_hand_landmarks_style(),
                            tracker.mp_styles.get_default_hand_connections_style()
                        )
                        xs = [int(lm.x * tracker.w) for lm in hand_lms.landmark]
                        ys = [int(lm.y * tracker.h) for lm in hand_lms.landmark]
                        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
                        cv2.rectangle(vis, (x1-8, y1-8), (x2+8, y2+8), (0, 255, 0), 2)
                        label = f"{hand_info.classification[0].label} {hand_info.classification[0].score:.2f}"
                        cv2.putText(vis, label, (x1, max(20, y1-10)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        for idx in [4, 8, 12, 16, 20]:
                            cx, cy = xs[idx], ys[idx]
                            tracker.draw_dot_px(vis, cx, cy, radius=6, bgr=(255, 0, 255))
            else:
                print([0,0,0])
                ema_val = 0.0
                now_ms = time.time() * 1000.0
                if serial_handler.ser and (now_ms - serial_handler.last_sent >= SEND_EVERY_MS) and (not serial_handler.last_packet_was_zero):
                    try:
                        serial_handler.send_color(0, 0, 0)
                        serial_handler.last_sent = now_ms
                        serial_handler.last_rgb = (0, 0, 0)
                        serial_handler.last_packet_was_zero = True
                        cv2.putText(vis, "RGB: 0,0,0 (no hands)", (10, 60),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                    except Exception:
                        cv2.putText(vis, "Serial ERR", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            now = time.time()
            tracker.fps = 0.9*tracker.fps + 0.1*(1.0/(now - tracker.prev_t))
            tracker.prev_t = now
            cv2.putText(vis, f"FPS: {tracker.fps:.1f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (50, 230, 50), 2)
            
            vis = tracker.boost_saturation_frame_bgr(vis, SATURATION_PERCENT)
            vis = tracker.adjustable_contrast(vis, alpha=CONTRAST_LEVEL)
            
            cv2.imshow("Hand Tracking (MediaPipe + OpenCV)", vis)
            if cv2.waitKey(1) & 0xFF in (27, ord('q')):
                break

    tracker.cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()