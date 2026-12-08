import cv2
import numpy as np
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils


def preprocess_image(pil_image):
    img_rgb = np.array(pil_image.convert("RGB"))
    annotated_img = img_rgb.copy()

    with mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5) as hands:
        results = hands.process(img_rgb)

        if not results.multi_hand_landmarks:
            return None, annotated_img

        hand_landmarks = results.multi_hand_landmarks[0]
        mp_drawing.draw_landmarks(annotated_img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        xs = np.array([lm.x for lm in hand_landmarks.landmark], dtype=np.float32)
        ys = np.array([lm.y for lm in hand_landmarks.landmark], dtype=np.float32)
        zs = np.array([lm.z for lm in hand_landmarks.landmark], dtype=np.float32)

        xs = xs - xs[0]
        ys = ys - ys[0]
        zs = zs - zs[0]

        combined = np.concatenate([xs, ys, zs])
        max_val = np.max(np.abs(combined))
        if max_val == 0:
            max_val = 1.0
        normalized = (combined / max_val).reshape(1, -1)

        return normalized, annotated_img