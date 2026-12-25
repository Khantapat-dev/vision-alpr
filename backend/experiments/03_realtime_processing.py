
import cv2

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Cannot open camera")

mode = "original"

try:
    while True:
        ret, frame = cap.read()

        if not ret:
            print("Cannot read frame")
            break

        if mode == "gray":
            display = cv2.cvtColor(
                frame, cv2.COLOR_BGR2GRAY
            )

        elif mode == "edges":
            gray = cv2.cvtColor(
                frame, cv2.COLOR_BGR2GRAY
            )
            display = cv2.Canny(gray, 100, 200)

        else:
            display = frame

        cv2.imshow("Vision - Real-time Processing", display)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("1"):
            mode = "original"

        elif key == ord("2"):
            mode = "gray"

        elif key == ord("3"):
            mode = "edges"

        elif key == ord("q"):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
