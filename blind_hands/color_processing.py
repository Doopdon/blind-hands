import math
import cv2
import numpy as np


class ColorProcessor:
    def __init__(self):
        print("ColorProcessor initialized")
        self.last_points = {}

        self.use_lab = True  # if False, you keep returning RGB

        # --- Tunables ---
        self.radius_scale = 0.15   # was 1.0
        self.r_min = 1
        self.r_max = 6             # was 30

        self.samples_min = 8       # was 32
        self.samples_max = 12      # was 128

        # --- Debug draw toggles ---
        self.debug_draw = True
        self.debug_draw_samples = True
        self.debug_draw_text = True
        self.debug_draw_edges = False

        # Whether to include sample_points in returned info dict
        # (they can be a lot of data; not needed unless debugging)
        self.return_sample_points = True

        # Canny thresholds (tune later)
        self.canny_t1 = 50
        self.canny_t2 = 150

        # Optional: thicken edges so overlap is less “pixel perfect”
        self.edge_dilate = 1  # 0=off, 1-2 good

        # Precompute a stable set of points inside a unit disk
        self.disk_points = self._make_unit_disk_points(256)

    def processPointsAndImage(self, image, all_points):
        """
        Returns:
            dict[str, dict]: finger_key -> info dict
        """
        info_by_finger = {}

        if not all_points:
            # print("No hands detected")
            return info_by_finger

        # --- Edge detection once per frame ---
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(gray, self.canny_t1, self.canny_t2)

        if self.edge_dilate and self.edge_dilate > 0:
            k = 2 * self.edge_dilate + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            edges = cv2.dilate(edges, kernel, iterations=1)

        if self.debug_draw_edges:
            # overlay edges in white (BGR)
            image[edges > 0] = (255, 255, 255)

        # Pick a hand
        hand_key = "hand" if "hand" in all_points else next(iter(all_points.keys()))
        fingers = all_points[hand_key]

        for finger_name in ["thumb", "index", "middle", "ring", "pinky"]:
            finger_point = fingers.get(finger_name)
            if finger_point is None:
                continue

            finger_key = f"{hand_key}-{finger_name}"

            rgbVal, labVal, delta, radius, n_samples, sample_points = self.getFingerInfo(
                finger_point, image, finger_key
            )

            # If we failed to sample color for some reason
            if radius is None:
                continue

            edge_hit = False
            if sample_points:
                for sx, sy in sample_points:
                    if edges[int(sy), int(sx)] != 0:
                        edge_hit = True
                        break

            x, y = finger_point
            dx, dy = delta
            motion = math.hypot(dx, dy)

            info = {
                "finger_name": finger_name,
                "hand_key": hand_key,
                "point": (int(x), int(y)),
                "delta": (int(dx), int(dy)),
                "motion": float(motion),
                "radius": int(radius),
                "n_samples": int(n_samples),
                "rgb": rgbVal,
                "lab": labVal,
                "edge_hit": bool(edge_hit),
            }

            if self.return_sample_points:
                info["sample_points"] = sample_points

            info_by_finger[finger_key] = info

            # print(
            #     f"{finger_key} RGB={rgbVal} LAB={labVal} Δ={delta} "
            #     f"r={radius} n={n_samples} edge_hit={edge_hit}"
            # )

            # --- Debug overlay ---
            if self.debug_draw:
                color = (0, 255, 255) if edge_hit else (0, 255, 0)  # yellow if hit else green
                cv2.circle(image, (int(x), int(y)), int(radius), color, 1)

                if self.debug_draw_samples and sample_points:
                    for sx, sy in sample_points:
                        cv2.circle(image, (int(sx), int(sy)), 1, (0, 0, 255), -1)

                if self.debug_draw_text:
                    label = f"{finger_name} r={radius}"
                    cv2.putText(
                        image,
                        label,
                        (int(x) + 8, int(y) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )

        return info_by_finger

    def getFingerInfo(self, finger_point, image, fingerKey):
        """
        Returns:
            rgb: (R,G,B) or None
            lab: (L,a,b) or None
            delta: (dx,dy)
            radius: int or None
            n_samples: int or None
            sample_points: list[(x,y)]
        """
        if finger_point is None:
            return None, None, (0, 0), None, None, []

        x, y = finger_point

        h, w = image.shape[:2]
        if not (0 <= x < w and 0 <= y < h):
            return None, None, (0, 0), None, None, []

        # --- movement delta ---
        last = self.last_points.get(fingerKey)
        if last is None:
            dx, dy = 0, 0
        else:
            dx = x - last[0]
            dy = y - last[1]

        # update last known
        self.last_points[fingerKey] = (x, y)

        motion = math.hypot(dx, dy)

        # --- radius from motion ---
        radius = int(motion * self.radius_scale)
        radius = self._clamp(radius, self.r_min, self.r_max)

        # --- samples from radius (bounded) ---
        n_samples = int(
            self.samples_min + (radius / self.r_max) * (self.samples_max - self.samples_min)
        )
        n_samples = self._clamp(n_samples, self.samples_min, self.samples_max)

        rgb, sample_points = self._avg_color_disk_samples(image, x, y, radius, n_samples)
        #  rgb, sample_points = self._percentile_bright_color_disk_samples(image, x, y, radius, n_samples)
        lab = self._rgb_to_lab(rgb) if self.use_lab else None

        return rgb, lab, (dx, dy), radius, n_samples, sample_points

    def _avg_color_disk_samples(self, image, x, y, radius, n_samples):
        h, w = image.shape[:2]

        # fast path
        if radius <= 1 or n_samples <= 1:
            b, g, r = image[y, x]
            return (int(r), int(g), int(b)), [(int(x), int(y))]

        total_b = total_g = total_r = 0
        count = 0
        sample_points = []

        for ox, oy in self.disk_points[:n_samples]:
            sx = x + int(ox * radius)
            sy = y + int(oy * radius)

            if 0 <= sx < w and 0 <= sy < h:
                b, g, r = image[sy, sx]
                total_b += int(b)
                total_g += int(g)
                total_r += int(r)
                count += 1
                sample_points.append((int(sx), int(sy)))

        if count == 0:
            return None, []

        return (total_r // count, total_g // count, total_b // count), sample_points
    
    def _percentile_bright_color_disk_samples(self, image, x, y, radius, n_samples, pct=95):
        h, w = image.shape[:2]

        if radius <= 1 or n_samples <= 1:
            b, g, r = image[y, x]
            return (int(r), int(g), int(b)), [(int(x), int(y))]

        samples = []
        sample_points = []

        for ox, oy in self.disk_points[:n_samples]:
            sx = x + int(ox * radius)
            sy = y + int(oy * radius)

            if 0 <= sx < w and 0 <= sy < h:
                b, g, r = image[sy, sx]
                yval = (77 * int(r) + 150 * int(g) + 29 * int(b)) >> 8
                samples.append((yval, int(r), int(g), int(b)))
                sample_points.append((int(sx), int(sy)))

        if not samples:
            return None, []

        samples.sort(key=lambda t: t[0])  # sort by brightness
        idx = int((pct / 100.0) * (len(samples) - 1))
        _, r, g, b = samples[idx]
        return (r, g, b), sample_points

    def _make_unit_disk_points(self, count: int):
        pts = []
        golden = (1 + 5 ** 0.5) / 2
        for i in range(count):
            t = (i + 0.5) / count
            r = math.sqrt(t)
            theta = 2 * math.pi * i / golden
            x = r * math.cos(theta)
            y = r * math.sin(theta)
            pts.append((x, y))
        return pts

    def _clamp(self, v, lo, hi):
        return lo if v < lo else hi if v > hi else v

    def _rgb_to_lab(self, rgb):
        """
        Convert one (R,G,B) tuple to OpenCV LAB.
        OpenCV uses L in [0..255], a,b in [0..255] with 128 as ~0.
        """
        if rgb is None:
            return None

        r, g, b = rgb
        bgr = np.uint8([[[b, g, r]]])  # shape (1,1,3)
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[0, 0]
        return int(lab[0]), int(lab[1]), int(lab[2])
