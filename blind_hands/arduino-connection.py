import serial
import serial.tools.list_ports
import time
import random

BAUD_RATE = 115200
FRAME_SIZE = 60


def pick_port():
    ports = list(serial.tools.list_ports.comports())

    print("Available ports:")
    for p in ports:
        print(f"  - {p.device} ({p.description})")

    for p in ports:
        dev = p.device.lower()
        desc = (p.description or "").lower()

        if "usbmodem" in dev or "usbserial" in dev or "arduino" in desc:
            print(f"Chosen port: {p.device}")
            return p.device

    raise RuntimeError("No Arduino-like USB serial port found.")


def open_serial():
    port = "/dev/cu.usbmodem1101" 
    print(f"Opening {port}...")
    ser = serial.Serial(port, 115200, timeout=2)
    time.sleep(2)
    return ser

def send_and_receive_frame(ser, frame):
    assert len(frame) == FRAME_SIZE

    print("Sending:")
    print(list(frame))

    ser.write(frame)
    ser.flush()

    received = ser.read(FRAME_SIZE)

    if len(received) != FRAME_SIZE:
        print(f"⚠️ Expected {FRAME_SIZE} bytes back, got {len(received)}")
    else:
        print("Received:")
        print(list(received))

    return received


def main():
    ser = open_serial()

    try:
        frame = bytes(random.randint(0, 255) for _ in range(FRAME_SIZE))
        send_and_receive_frame(ser, frame)
    finally:
        ser.close()
        print("Closed serial.")


if __name__ == "__main__":
    main()
