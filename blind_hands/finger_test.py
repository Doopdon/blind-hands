# finger-test.py
#
# Auto-connects to the first Arduino-like serial port it can find.
# Provides: send_index_finger(finger_dict)
# Expects finger_dict in the same shape you showed:
#   {
#     "thumb":  (b-, b+, a-, a+, dark, edge)  OR
#     "index":  (b-, b+, a-, a+, dark, edge)  OR
#     "middle": ...
#   }
# or any dict where finger names map to a 6-tuple.
#
# It will:
#   - read ONLY the index finger
#   - use first 5 values: b-, b+, a-, a+, dark
#   - send dark -> motors 1 & 2
#   - send a-  -> motor 3, a+ -> motor 4
#   - send b-  -> motor 5, b+ -> motor 6
#
# IMPORTANT: This matches your "16 raw bytes per frame" Arduino/PCA setup.

import time
from typing import Dict, Tuple, Any, Optional

import serial
import serial.tools.list_ports

Motor5 = Tuple[int, int, int, int, int]  # (b_neg, b_pos, a_neg, a_pos, darkness, edge)


def _clamp255(x: Any) -> int:
    try:
        v = int(x)
    except Exception:
        v = 0
    if v < 0:
        return 0
    if v > 255:
        return 255
    return v


def pick_arduino_port() -> str:
    ports = list(serial.tools.list_ports.comports())

    for p in ports:
        print("Found:", p.device, "|", p.description)

    for p in ports:
        d = (p.device or "").lower()
        desc = (p.description or "").lower()
        if "usbmodem" in d or "usbserial" in d or "arduino" in desc:
            return p.device

    raise RuntimeError("No Arduino-like serial port found. Is it plugged in?")


class FingerTest:
    NUM_CHANNELS = 16

    def __init__(
        self,
        baud: int = 115200,
        motor_to_channel: Optional[Dict[int, int]] = None,
        connect_sleep_s: float = 2.0,
    ):
        if motor_to_channel is None:
            motor_to_channel = {
                0:0,
                1:1,
                2:2,
                3:3,
                4:4,
                5:5
            }

        self.motor_to_channel = motor_to_channel

        self.port = pick_arduino_port()
        self.ser = serial.Serial(self.port, baud, timeout=1)
        time.sleep(connect_sleep_s)
        print("Using port:", self.port)

        # Ensure motors start off
        self.send_raw_frame({})

    def close(self) -> None:
        try:
            self.send_raw_frame({})
        finally:
            try:
                self.ser.close()
            except Exception:
                pass

    def send_raw_frame(self, pwm_by_motor: Dict[int, int]) -> None:
        frame = [0] * self.NUM_CHANNELS

        for motor_num, pwm in pwm_by_motor.items():
            if motor_num not in self.motor_to_channel:
                continue
            ch = self.motor_to_channel[motor_num]
            frame[ch] = _clamp255(pwm)

        self.ser.write(bytes(frame))


    def send_to_motors(self, motorVals: Motor5) -> None:
        try:
            print(motorVals)

            a, b, c, d, e = motorVals

            def scale(v):
                return int(v * 150 / 255)

            self.send_raw_frame(
                {
                    0: scale(a),
                    1: scale(b),
                    2: scale(c),
                    3: scale(d),
                    4: scale(e),
                }
            )
        except Exception as ex:
            print("Error sending to motors:", ex)

    def send_index_finger(self, finger_dict: Dict[str, Motor5]) -> None:
        """
        Reads the dict and outputs ONLY the index finger.
        Routes:
          dark -> motors 1,2
          a-   -> motor 3
          a+   -> motor 4
          b-   -> motor 5
          b+   -> motor 6
        """
        if not finger_dict:
            return

        idx = finger_dict.get("index", (0, 0, 0, 0, 0, 0))
        b_neg, b_pos, a_neg, a_pos, dark, _edge = idx

        self.send_raw_frame(
            {
                1: dark,
                2: dark,
                3: a_neg,
                4: a_pos,
                5: b_neg,
                6: b_pos,
            }
        )


if __name__ == "__main__":
    # Tiny sanity test (optional).
    # Run: python3 finger-test.py
    ft = FingerTest()
    try:
        demo = {
            "index": (0, 80, 0, 40, 120, 0),  # b+ yellow, a+ red, dark medium
        }
        while True:
            ft.send_index_finger(demo)
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        ft.close()
