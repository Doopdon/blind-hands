import cv2
import time

CAM_INDEX = 0
WIDTH, HEIGHT = 640, 480   # try 1280x720 too
SHOW = True

def main():
    cap = cv2.VideoCapture(CAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    # cap.set(cv2.CAP_PROP_FPS, 60)  # usually ignored; leave commented

    if not cap.isOpened():
        print("Could not open camera")
        return

    fps_last_t = time.time()
    frame_count = 0
    fps = 0.0

    print("Starting camera FPS test...")
    print(f"Resolution: {WIDTH}x{HEIGHT}")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Frame grab failed")
            break

        frame_count += 1
        now = time.time()
        dt = now - fps_last_t

        if dt >= 1.0:
            fps = frame_count / dt
            frame_count = 0
            fps_last_t = now
            print(f"FPS: {fps:.1f}")

        if SHOW:
            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow("camera_fps_test", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
