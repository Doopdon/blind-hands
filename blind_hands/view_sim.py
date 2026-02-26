import cv2
import numpy as np


class ViewSim:
    """
    Persistent painting canvas. Each frame, call update(frame_shape, info_by_finger)
    then show it with cv2.imshow.
    """

    def __init__(self):
        self.canvas = None
        self.enabled = True
                # Which fingers are allowed to paint (set to None for all)
        self.only_finger = None # "thumb"|"index"|"middle"|"ring"|"pinky"|None


        # Tunables
        self.alpha_fade = 0.0
        # 0.0 = no fading (infinite paint)
        # 0.01 - 0.10 = gradually fades old paint each frame

        self.draw_hud = True
        self.draw_finger_labels = False

        # Background color (BGR)
        self.bg_bgr = (0, 0, 0)

    def ensure_canvas(self, frame_shape):
        h, w = frame_shape[:2]
        if self.canvas is None or self.canvas.shape[:2] != (h, w):
            self.canvas = np.zeros((h, w, 3), dtype=np.uint8)
            self.canvas[:] = self.bg_bgr

    def clear(self):
        if self.canvas is not None:
            self.canvas[:] = self.bg_bgr

    def toggle(self):
        self.enabled = not self.enabled

    def set_fade(self, alpha_fade: float):
        self.alpha_fade = float(np.clip(alpha_fade, 0.0, 1.0))

    def update(self, frame_shape, info_by_finger: dict):
        """
        frame_shape: shape of the live camera frame (image.shape)
        info_by_finger: dict returned by ColorProcessor.processPointsAndImage(...)
        Returns the canvas (np.uint8 BGR image).
        """
        self.ensure_canvas(frame_shape)

        if not self.enabled:
            return self.canvas

        # Optional fade: blend canvas toward background each frame
        if self.alpha_fade > 0.0:
            # canvas = canvas*(1-a) + bg*a
            bg = np.zeros_like(self.canvas)
            bg[:] = self.bg_bgr
            self.canvas = cv2.addWeighted(self.canvas, 1.0 - self.alpha_fade, bg, self.alpha_fade, 0)

        if not info_by_finger:
            return self.canvas

        # Draw paint strokes
        for finger_key, info in info_by_finger.items():
            x, y = info.get("point", (None, None))
            radius = info.get("radius", 0)
            rgb = info.get("rgb", None)
            edge_hit = info.get("edge_hit", False)

            finger_name = info.get("finger_name", None)
            if self.only_finger is not None and finger_name != self.only_finger:
                continue


            if x is None or y is None:
                continue

            # Clamp radius for drawing sanity (you can tune this)
            radius = int(max(1, min(int(radius), 80)))

            # Choose paint color
            if rgb is not None:
                r, g, b = rgb
                bgr = (int(b), int(g), int(r))
            else:
                # fallback color if sampling failed
                bgr = (128, 128, 128)

            # Optional: if edge_hit, tint it toward yellow to visualize edge interactions
            # if edge_hit:
            #     # blend bgr with yellow-ish (BGR: (0,255,255))
            #     bgr = (
            #         int((bgr[0] + 0) / 2),
            #         int((bgr[1] + 255) / 2),
            #         int((bgr[2] + 255) / 2),
            #     )

            # Draw filled circle ("brush dab")
            cv2.circle(self.canvas, (int(x), int(y)), radius, bgr, thickness=-1)

            if self.draw_finger_labels:
                label = f"{finger_key} r={radius}"
                cv2.putText(
                    self.canvas,
                    label,
                    (int(x) + 8, int(y) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

        if self.draw_hud:
            hud = "ViewSim: [C]lear  [V]toggle  [F/G] fade-/+  [Esc] quit"
            cv2.putText(
                self.canvas,
                hud,
                (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                self.canvas,
                f"fade={self.alpha_fade:.3f}",
                (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        return self.canvas

    def handle_key(self, key: int):
        """
        Pass the result of cv2.waitKey(1) into this.
        Returns True if caller should quit.
        """
        if key == 27:  # ESC
            return True
        if key in (ord("c"), ord("C")):
            self.clear()
        if key in (ord("v"), ord("V")):
            self.toggle()
        if key in (ord("f"), ord("F")):
            self.set_fade(self.alpha_fade - 0.01)
        if key in (ord("g"), ord("G")):
            self.set_fade(self.alpha_fade + 0.01)
        return False
