import cv2
import numpy as np
import math as m

distance_threshold = 0.06912

# ---- Camera Auto Detect ----
frame = None
for i in range(3):   # try first 3 indexes (0,1,2)
    cam = cv2.VideoCapture(i)
    if cam.isOpened():
        print(f"Camera found at index {i}")
        frame = cam
        break

if frame is None:
    print("No camera detected! Please check your webcam connection.")
    exit()

# ---- Main Loop ----
while True:
    ok, img = frame.read()
    if not ok:
        print("Failed to read from camera.")
        break
    
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    lower_yellow = np.array([20, 100, 100])
    upper_yellow = np.array([30, 255, 255])

    mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
    result = cv2.bitwise_and(img, img, mask=mask)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    le = 65
    XY = []

    for i in contours:
        if cv2.contourArea(i) > 500:
            text = chr(le)
            le += 1
            x, y, w, h = cv2.boundingRect(i)

            cx = x + (w // 2)
            cy = y + (h // 2)
            XY.append([cx, cy])

            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 3)
            cv2.circle(img, (cx, cy), 5, (0, 0, 255), -1)
            cv2.putText(img, f'{text}', (cx - 50, cy + 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 3)

    # Draw distance between detected objects
    for i in range(len(XY) - 1):
        x1, y1 = XY[i]
        x2, y2 = XY[i + 1]
        distance = m.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)

        tx = (x1 + x2) // 2
        ty = (y1 + y2) // 2
        cv2.line(img, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.putText(img, f'{distance * distance_threshold:.2f} cm', (tx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 4)

    # Show windows
    cv2.imshow("HSV", hsv)
    cv2.imshow("Mask", mask)
    cv2.imshow("Result", result)
    cv2.imshow("Final Output", img)

    if cv2.waitKey(1) == ord("q"):
        break

frame.release()
cv2.destroyAllWindows()
