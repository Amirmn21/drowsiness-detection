import cv2
import numpy as np
from keras.models import load_model
from pygame import mixer
import time

# Load sound
mixer.init()
sound = mixer.Sound('alarm.wav')

# Load haarcascade classifiers
face_cascade = cv2.CascadeClassifier('haar cascade files/haarcascade_frontalface_alt.xml')
leye_cascade = cv2.CascadeClassifier('haar cascade files/haarcascade_lefteye_2splits.xml')
reye_cascade = cv2.CascadeClassifier('haar cascade files/haarcascade_righteye_2splits.xml')

# Load model
model = load_model('models/cnnCat2.h5', compile=False)

# Color theme
COLORS = {
    'background': (25, 25, 35),
    'text': (240, 240, 240),
    'alert': (0, 0, 255),
    'face': (80, 80, 80),
    'eye_open': (0, 255, 120),
    'eye_closed': (255, 80, 80),
    'status_bar': (35, 35, 45),
    'graph_bar': (50, 50, 60)
}

def draw_advanced_graph(score, width):
    """Draw a stylized score bar"""
    graph = np.zeros((100, width - 40, 3), dtype=np.uint8)
    graph[:] = COLORS['graph_bar']
    bar_width = int((score / 20) * (width - 40))

    # Drowsy segment
    cv2.rectangle(graph, (0, 0), (bar_width, 100), (0, 0, 255), -1)
    # Alert segment
    cv2.rectangle(graph, (bar_width, 0), (width - 40, 100), (0, 180, 0), -1)

    cv2.putText(graph, "Drowsy", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS['text'], 1)
    cv2.putText(graph, "Alert", (width - 140, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS['text'], 1)

    return graph

cap = cv2.VideoCapture(0)
score = 0
thicc = 2
font = cv2.FONT_HERSHEY_SIMPLEX

while True:
    ret, frame = cap.read()
    if not ret:
        break

    height, width = frame.shape[:2]

    # Dark background overlay
    #overlay = frame.copy()
    #cv2.rectangle(overlay, (0, 0), (width, height), COLORS['background'], -1)
    #cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    left_eye = leye_cascade.detectMultiScale(gray)
    right_eye = reye_cascade.detectMultiScale(gray)

    rpred = [99]
    for (x, y, w, h) in right_eye:
        r_eye = gray[y:y + h, x:x + w]
        r_eye = cv2.resize(r_eye, (24, 24)) / 255.0
        r_eye = r_eye.reshape(1, 24, 24, 1)
        rpred = np.argmax(model.predict(r_eye), axis=-1)
        color = COLORS['eye_closed'] if rpred[0] == 0 else COLORS['eye_open']
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        break

    lpred = [99]
    for (x, y, w, h) in left_eye:
        l_eye = gray[y:y + h, x:x + w]
        l_eye = cv2.resize(l_eye, (24, 24)) / 255.0
        l_eye = l_eye.reshape(1, 24, 24, 1)
        lpred = np.argmax(model.predict(l_eye), axis=-1)
        color = COLORS['eye_closed'] if lpred[0] == 0 else COLORS['eye_open']
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        break

    if rpred[0] == 0 and lpred[0] == 0:
        score = min(20, score + 1)
        status = "CLOSED"
    else:
        score = max(0, score - 1)
        status = "OPEN"

    # Info Panel
    panel_height = 200
    info_panel = np.zeros((panel_height, width, 3), dtype=np.uint8)
    info_panel[:] = COLORS['status_bar']
 
    eye_color = COLORS['eye_closed'] if status == "CLOSED" else COLORS['eye_open']
    cv2.putText(info_panel, f"Eye Status: {status}", (30, 40), font, 0.8, eye_color, 2, cv2.LINE_AA)
    cv2.putText(info_panel, f"Drowsiness Score: {score}/20", (30, 90), font, 0.7, COLORS['text'], 2, cv2.LINE_AA)

    # Add graph
    graph = draw_advanced_graph(score, width)
    info_panel[100:200, 20:width - 20] = graph

    frame[height - panel_height:height, 0:width] = info_panel

    # Alert
    if score >= 6:
        try:
            sound.play()
        except:
            pass
        cv2.putText(frame, "!!! WAKE UP !!!", (width // 4, height // 2 - 100),
                    font, 1.5, COLORS['alert'], 4, cv2.LINE_AA)
        alert_overlay = frame.copy()
        cv2.rectangle(alert_overlay, (0, 0), (width, height - panel_height), COLORS['alert'], thicc)
        cv2.addWeighted(alert_overlay, 0.2, frame, 0.8, 0, frame)

        thicc = min(thicc + 2, 16)
    else:
        thicc = max(thicc - 2, 2)

    # FPS
    fps = cap.get(cv2.CAP_PROP_FPS)
    cv2.putText(frame, f"FPS: {int(fps)}", (width - 120, 30),
                font, 0.6, COLORS['text'], 1, cv2.LINE_AA)

    cv2.imshow("Advanced Drowsiness Detector", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
