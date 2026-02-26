import mediapipe as mp
import time
try:
    import cv2
    _HAS_CV2 = True
except ImportError:
    _HAS_CV2 = False


# === Tunables ===
CAM_INDEX = 1
TARGET_W, TARGET_H =  640, 480
MAX_NUM_HANDS = 1
MIN_DET_CONF = 0.6
MIN_TRACK_CONF = 0.5
BAUD = 9600
SEND_EVERY_MS = 20
CHANGE_THRESHOLD = 3
MAX_PWM = 200
SATURATION_PERCENT = 50
DISABLE_HAND_TRACKING = False

# Toggle this
MULTI_HAND = False
MAX_NUM_HANDS = 2 if MULTI_HAND else 1

class HandTracker:
    def __init__(self):
        print("creating Hand Tracker...")
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_styles  = mp.solutions.drawing_styles

        self.cap = cv2.VideoCapture(CAM_INDEX)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  TARGET_W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, TARGET_H)
        self.cap.set(cv2.CAP_PROP_FPS, 60)

        self.w, self.h = None, None
        self.showSkelliton = False
        self.prev_t, self.fps = time.time(), 0.0

    def initHandTracker(self, callback=None):
        print("Initializing hand tracker...")

        if not _HAS_CV2:
            raise RuntimeError("OpenCV (cv2) is not installed.")

        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open camera index {CAM_INDEX}")

        with self.mp_hands.Hands(
            model_complexity=1,
            max_num_hands=MAX_NUM_HANDS,
            min_detection_confidence=MIN_DET_CONF,
            min_tracking_confidence=MIN_TRACK_CONF
        ) as hands:

            while True:
                ok, frame_bgr = self.cap.read()
                if not ok:
                    print("⚠️ No frame from camera.")
                    break

                if DISABLE_HAND_TRACKING:
                    if callback:
                        callback(frame_bgr, {})
                    # still allow quitting
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q') or key == 27:
                        break
                    continue

                self.h, self.w = frame_bgr.shape[:2]

                # MediaPipe expects RGB
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                frame_rgb.flags.writeable = False
                results = hands.process(frame_rgb)
                frame_rgb.flags.writeable = True

                # Draw landmarks on all detected hands
                if results.multi_hand_landmarks and self.showSkelliton:
                    for hand_landmarks in results.multi_hand_landmarks:
                        self.mp_drawing.draw_landmarks(
                            frame_bgr,
                            hand_landmarks,
                            self.mp_hands.HAND_CONNECTIONS,
                            self.mp_styles.get_default_hand_landmarks_style(),
                            self.mp_styles.get_default_hand_connections_style(),
                        )

                # ---- MULTI-HAND POINTS COLLECTION ----
                all_points = {}  # will hold {"hand"/"left"/"right": {finger:(x,y),...}}

                hands_lm = results.multi_hand_landmarks or []
                handedness = results.multi_handedness or []

                for i, hand_lm in enumerate(hands_lm):
                    # label the hand
                    if MULTI_HAND and i < len(handedness):
                        label = handedness[i].classification[0].label.lower()  # "left" / "right"
                    else:
                        label = "hand" if not MULTI_HAND else f"hand{i}"

                    # collect finger points for this hand
                    all_points[label] = {
                        "thumb":  self.get_pointed_pixel(frame_bgr, hand_lm, finger="thumb",  t=0.8, use_dip=False, debug_draw=True),
                        "index":  self.get_pointed_pixel(frame_bgr, hand_lm, finger="index",  t=0.8, use_dip=False, debug_draw=True),
                        "middle": self.get_pointed_pixel(frame_bgr, hand_lm, finger="middle", t=0.8, use_dip=False, debug_draw=True),
                        "ring":   self.get_pointed_pixel(frame_bgr, hand_lm, finger="ring",   t=0.8, use_dip=False, debug_draw=True),
                        "pinky":  self.get_pointed_pixel(frame_bgr, hand_lm, finger="pinky",  t=0.8, use_dip=False, debug_draw=True),
                    }

                    # in single-hand mode, only process the first detected hand
                    if not MULTI_HAND:
                        break

                # If you want, call back with the frame + points
                if callback:
                    callback(frame_bgr, all_points)

                # Show window
                # cv2.imshow("Hand Tracker", frame_bgr)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:
                    break

        self.cap.release()
        cv2.destroyAllWindows()


    def _clamp_int(self, v, lo, hi):
        return max(lo, min(hi, int(v)))

    def get_pointed_pixel(self, frame_bgr, hand_landmarks, finger="index",
                      t=0.6, use_dip=False, debug_draw=True):

        if hand_landmarks is None:
            return None

        lm = hand_landmarks.landmark
        HL = self.mp_hands.HandLandmark

        FINGER_MAP = {
            "thumb":  (HL.THUMB_IP,         None,               HL.THUMB_TIP),
            "index":  (HL.INDEX_FINGER_PIP, HL.INDEX_FINGER_DIP, HL.INDEX_FINGER_TIP),
            "middle": (HL.MIDDLE_FINGER_PIP,HL.MIDDLE_FINGER_DIP,HL.MIDDLE_FINGER_TIP),
            "ring":   (HL.RING_FINGER_PIP,  HL.RING_FINGER_DIP,  HL.RING_FINGER_TIP),
            "pinky":  (HL.PINKY_PIP,        HL.PINKY_DIP,        HL.PINKY_TIP),
        }

        if finger not in FINGER_MAP:
            return None

        pip_i, dip_i, tip_i = FINGER_MAP[finger]
        if use_dip and dip_i is not None:
            joint = lm[dip_i]
        else:
            joint = lm[pip_i]

        tip = lm[tip_i]

        dx = tip.x - joint.x
        dy = tip.y - joint.y

        px_norm = tip.x + t * dx
        py_norm = tip.y + t * dy

        h, w = frame_bgr.shape[:2]
        px = self._clamp_int(px_norm * w, 0, w - 1)
        py = self._clamp_int(py_norm * h, 0, h - 1)

        if debug_draw:
            jx = self._clamp_int(joint.x * w, 0, w - 1)
            jy = self._clamp_int(joint.y * h, 0, h - 1)
            tx = self._clamp_int(tip.x * w, 0, w - 1)
            ty = self._clamp_int(tip.y * h, 0, h - 1)

            cv2.line(frame_bgr, (jx, jy), (tx, ty), (255,255,255), 2)
            cv2.circle(frame_bgr, (px, py), 8, (255,255,255), 2)
            cv2.putText(frame_bgr, finger, (px+6, py-6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

        return (px, py)




            

