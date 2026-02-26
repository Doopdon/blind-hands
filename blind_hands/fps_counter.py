import time
import cv2

class FPSCounter:
    def __init__(self, update_every_sec: float = 1.0):
        self.update_every_sec = update_every_sec
        self.last_t = time.time()
        self.frame_count = 0
        self.fps = 0.0

    def tick(self) -> float:
        """Call once per frame. Returns current FPS (smoothed by update period)."""
        self.frame_count += 1
        now = time.time()
        dt = now - self.last_t
        if dt >= self.update_every_sec:
            self.fps = self.frame_count / dt
            self.frame_count = 0
            self.last_t = now
        return self.fps

    def draw(self, image, x=10, y=30):
        """Draw current FPS onto the given BGR image."""
        cv2.putText(
            image,
            f"FPS: {self.fps:5.1f}",
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
