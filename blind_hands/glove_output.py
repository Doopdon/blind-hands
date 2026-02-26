from typing import Dict, Optional, Any, Tuple

PWM_MAX = 255
Motor5 = Tuple[int, int, int, int, int]

FINGER_ORDER = ["thumb", "index", "middle", "ring", "pinky"]
from enum import Enum

class LabComponent(Enum):
    RED = "red"
    GREEN = "green"
    BLUE = "blue"
    YELLOW = "yellow"


def _clamp_int(x: float, lo: int = 0, hi: int = PWM_MAX) -> int:
    if x < lo:
        return lo
    if x > hi:
        return hi
    return int(round(x))


def _lab_to_brightness_pwm(
    lab: Optional[Any],
    component: Optional[LabComponent] = None,
    invert: bool = False,
    chroma_scale: float = 1.0,   # how strong color influence is
) -> int:

    if not lab:
        return 0

    try:
        L = float(lab[0])      # 0–255 in OpenCV
        a = float(lab[1])      # 0–255, 128 neutral
        b = float(lab[2])      # 0–255, 128 neutral
    except (TypeError, ValueError, IndexError):
        return 0

    # Base brightness
    value = L

    # Center a/b around zero
    a_centered = a - 128.0
    b_centered = b - 128.0

    # Add selected component
    if component == LabComponent.RED:
        value += max(0.0, a_centered) * chroma_scale

    elif component == LabComponent.GREEN:
        value += max(0.0, -a_centered) * chroma_scale

    elif component == LabComponent.YELLOW:
        value += max(0.0, b_centered) * chroma_scale

    elif component == LabComponent.BLUE:
        value += max(0.0, -b_centered) * chroma_scale
    
    elif component is None:
        chroma = (a_centered ** 2 + b_centered ** 2) ** 0.5
        value += chroma * chroma_scale

    pwm = _clamp_int(value)

    if invert:
        pwm = PWM_MAX - pwm

    return pwm


def compute(
    info_by_finger: Dict[str, dict],
    invert_darkness: bool = False,
) -> Motor5:
    """
    Returns Motor5 tuple: (thumb, index, middle, ring, pinky)
    Each value is 0–255 integer brightness.
    """

    if not info_by_finger:
        return (0, 0, 0, 0, 0)

    # Pick first instance of each finger_name
    by_name: Dict[str, dict] = {}
    for _, info in info_by_finger.items():
        fn = info.get("finger_name")
        if fn and fn not in by_name:
            by_name[fn] = info

    def to_u8(x) -> int:
        try:
            v = int(round(float(x)))
        except Exception:
            return 0
        if v < 0:
            return 0
        if v > 255:
            return 255
        return v

    values = []

    for fn in FINGER_ORDER:
        info = by_name.get(fn)
        lab = info.get("lab") if info else None

        if fn == "index":
            pwm = _lab_to_brightness_pwm(
                lab,
                component=None,
                invert=invert_darkness,
            )
        elif fn == "middle":
            pwm = _lab_to_brightness_pwm(
                lab,
                component=None,
                invert=invert_darkness,
            )
        elif fn == "ring":
            pwm = _lab_to_brightness_pwm(
                lab,
                component=None,
                invert=invert_darkness,
            )
        elif fn == "pinky":
            pwm = _lab_to_brightness_pwm(
                lab,
                component=None,
                invert=invert_darkness,
            )
        elif fn == "thumb":
            pwm = _lab_to_brightness_pwm(
                lab,
                component=None,
                invert=invert_darkness,
            )

        values.append(to_u8(pwm))

    while len(values) < 5:
        values.append(0)

    return tuple(values[:5])