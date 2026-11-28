"""Find green polka dots in a video and mark each one's centre with a red dot.

Input:  "Video 1.mp4"
Output: "Output1.mp4" (same size and frame rate as the input)
"""
import cv2
import numpy as np

INPUT = "Video 1.mp4"
OUTPUT = "Output1.mp4"

# HSV range for the green dots (OpenCV hue runs 0-179)
LOWER_GREEN = np.array([35, 65, 0])
UPPER_GREEN = np.array([60, 255, 255])

cap = cv2.VideoCapture(INPUT)
if not cap.isOpened():
    raise SystemExit(f"Cannot open {INPUT}")

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
writer = cv2.VideoWriter(OUTPUT, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

while True:
    ret, frame = cap.read()
    if not ret:  # end of video
        break

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, LOWER_GREEN, UPPER_GREEN)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for c in contours:
        m = cv2.moments(c)
        if m["m00"] == 0:  # skip degenerate contours instead of drawing at (0, 0)
            continue
        cx, cy = int(m["m10"] / m["m00"]), int(m["m01"] / m["m00"])
        cv2.circle(frame, (cx, cy), 10, (0, 0, 255), -1)

    writer.write(frame)
    cv2.imshow("result", frame)
    if cv2.waitKey(1) == 27:  # Esc stops early
        break

writer.release()
cap.release()
cv2.destroyAllWindows()
