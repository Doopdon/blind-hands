from multiprocessing.util import info

import cv2
from hand_tracking import HandTracker
from color_processing import ColorProcessor
from view_sim import ViewSim
import glove_output
from fps_counter import FPSCounter
from finger_test import FingerTest

def main():
    tracker = HandTracker()
    processor = ColorProcessor()
    view = ViewSim()
    # motor_mapper = MotorMapper(invert_darkness=False)
    # fingerTest = FingerTest()

    fps = FPSCounter(update_every_sec=1.0)

    def frameProcess(image, all_points):
        info = processor.processPointsAndImage(image, all_points)

        # canvas = view.update(image.shape, info)

        if info:
            # print(info)
            output = glove_output.compute(info)
            print(output)
            # fingerTest.send_to_motors(output)
        else :
            print("No info")
            # fingerTest.send_to_motors((0, 0, 0, 0, 0))
        
        # FPS: tick + draw BEFORE imshow
        fps.tick()
        fps.draw(image)

        cv2.imshow("camera", image)
        # cv2.imshow("paint", canvas)

        key = cv2.waitKey(1) & 0xFF
        if view.handle_key(key):
            raise SystemExit

    tracker.initHandTracker(frameProcess)

if __name__ == "__main__":
    main()
