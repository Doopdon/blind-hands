import cv2

def preview(idx):
    cap = cv2.VideoCapture(idx, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        print(f"Index {idx} failed to open")
        return

    print(f"Showing index {idx}. Press q to quit this preview.")
    while True:
        ok, frame = cap.read()
        if not ok:
            print("read failed")
            break

        cv2.putText(frame, f"CAM INDEX {idx}", (30, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255,255,255), 3, cv2.LINE_AA)

        cv2.imshow("preview", frame)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

#preview(0)
preview(1)
