import serial
import time
import serial.tools.list_ports

def pick_port() -> str:
    ports = list(serial.tools.list_ports.comports())

    # Print what we see (useful debugging)
    for p in ports:
        print("Found:", p.device, "|", p.description)

    # Prefer Arduino-like devices
    for p in ports:
        d = (p.device or "").lower()
        desc = (p.description or "").lower()
        if "usbmodem" in d or "usbserial" in d or "arduino" in desc:
            return p.device

    raise RuntimeError("No serial ports found (Arduino not detected).")

PORT = pick_port()
BAUD = 115200

ser = serial.Serial(PORT, BAUD, timeout=1)
time.sleep(2)
print("Using port:", PORT)

NUM_CHANNELS = 16
FULL = 255
OFF = 0

# Motor number (1–6) → PCA channel index (0–15)
motor_to_channel = {
    # 1: 4, #
    # 2: 6,
    # 3: 5, #
    # 4: 1, #
    # 5: 3, #
    # 6: 2,
    1:1,
    2:2,
    3:3,
    4:4,
    5:5,
    6:6,
}

# Motors that must never overlap with each other
EXCLUSIVE_SET = {2, 3, 4, 5}

def send_frame(active_motors):
    """active_motors: iterable of motor numbers, e.g. [1,4]"""
    frame = [OFF] * NUM_CHANNELS
    for m in active_motors:
        ch = motor_to_channel[m]
        frame[ch] = FULL
    ser.write(bytes(frame))

def play_sequence(seq, pulse_s=0.08, gap_s=0.02):
    """
    Plays a list like [1,2,4,6] by building frames that obey:
      - at most one of {2,3,4,5} per frame
      - motors 1 and 6 may overlap with that one
    """
    i = 0
    while i < len(seq):
        m = seq[i]
        print(m)

        if m in EXCLUSIVE_SET:
            active = [m]

            # If the previous or next entries are 1 or 6, include them simultaneously.
            if i > 0 and seq[i - 1] in (1, 6):
                active.append(seq[i - 1])
            if i + 1 < len(seq) and seq[i + 1] in (1, 6):
                active.append(seq[i + 1])

            send_frame(active)
            time.sleep(pulse_s)
            send_frame([])
            time.sleep(gap_s)

        else:
            # m is 1 or 6
            send_frame([m])
            time.sleep(pulse_s)
            send_frame([])
            time.sleep(gap_s)

        i += 1

try:
    seq1 = [1, 2, 3, 4, 5, 6]

    while True:
        play_sequence(seq1, pulse_s=2, gap_s=0.03)
        time.sleep(0.5)

except KeyboardInterrupt:
    send_frame([])
    ser.close()
