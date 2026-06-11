from ultralytics import YOLO
import cv2
import pygame
import threading
import time
import os

MODEL_PATH = "yolo26s.pt"
ALARM_SOUND = "/home/goge/Desktop/hello/.venv-1/alarm-warning-beeps-ra-music-1-00-02.mp3"

CONFIDENCE = 0.60

TARGET_CLASSES = [
    "monkey"
]

# LOAD MODEL

model = YOLO("yolo26s.pt")
# SOUND SYSTEM
pygame.mixer.init()

alarm_running = False


def alarm_loop():
    global alarm_running

    pygame.mixer.music.load(ALARM_SOUND)

    while alarm_running:
        if not pygame.mixer.music.get_busy():
            pygame.mixer.music.play()

        time.sleep(0.1)


def start_alarm():
    global alarm_running

    if not alarm_running:
        alarm_running = True

        threading.Thread(
            target=alarm_loop,
            daemon=True
        ).start()


def stop_alarm():
    global alarm_running

    alarm_running = False

    pygame.mixer.music.stop()


# CAMERA
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera not found")
    exit()

print("Monitoring started...")

last_save = 0

while True:

    ret, frame = cap.read()

    if not ret:
        break

    results = model.predict(
        frame,
        conf=CONFIDENCE,
        verbose=False
    )

    monkey_detected = False

    for box in results[0].boxes:

        cls_id = int(box.cls[0])

        label = model.names[cls_id]

        conf = float(box.conf[0])

        if label.lower() in TARGET_CLASSES:

            monkey_detected = True

            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0]
            )

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                3
            )

            cv2.putText(
                frame,
                f"{label} {conf:.2f}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

    # ALARM
    if monkey_detected:

        start_alarm()

        cv2.putText(
            frame,
            "MONKEY DETECTED!",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 0, 255),
            3
        )

        current_time = time.time()

        if current_time - last_save > 5:

            filename = (
                f"monkey_{int(current_time)}.jpg"
            )

            cv2.imwrite(
                filename,
                frame
            )

            print(
                f"Saved: {filename}"
            )

            last_save = current_time

    else:
        stop_alarm()

    cv2.imshow(
        "Monkey Detection System",
        frame
    )

    key = cv2.waitKey(1)

    if key == ord('q'):
        break

stop_alarm()

cap.release()
cv2.destroyAllWindows()q