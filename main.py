import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
padding = 20

text = "PODE NAO MAN"
font = cv2.FONT_HERSHEY_SIMPLEX
font_scale = 0.8
color = (0, 0, 255)
thickness = 2


def finger_is_up(landmarks, tip, pip, margin=0.04):
    return landmarks[tip].y < landmarks[pip].y + margin


def gesture_v_c(landmarks):
    dedos = get_finger_states(landmarks)

    return dedos["indicador"] and dedos["medio"] and not dedos["anelar"] and not dedos["mindinho"]


def gesture_the_l(landmarks):
    dedos = get_finger_states(landmarks)

    return dedos['polegar'] and dedos["indicador"] and not dedos["medio"] and not dedos["anelar"] and not dedos["mindinho"]


def gesture_C(landmarks):
    dedos = get_finger_states(landmarks)

    if dedos["mindinho"] or dedos["anelar"] or dedos["medio"]:
        return False

    dist_x = abs(landmarks[8].x - landmarks[4].x)
    dist_y = landmarks[8].y - landmarks[0].y

    if dist_x > dist_y:
        return True
    else:
        return False


def get_finger_states(landmarks):
    dedos = {
        "indicador": finger_is_up(landmarks, 8, 6),
        "medio":     finger_is_up(landmarks, 12, 10),
        "anelar":    finger_is_up(landmarks, 16, 14),
        "mindinho":  finger_is_up(landmarks, 20, 18),
        "polegar":  finger_is_up(landmarks, 4, 2),
    }

    return dedos


with mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
) as hands:

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)

        height, width, _ = frame.shape

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:

                # Converter landmarks normalizados para escala de pixels
                landmarks_list = []
                hand_x_positions, hand_y_positions = [], []
                for id, landmark in enumerate(hand_landmarks.landmark):
                    px, py = int(landmark.x * width), int(landmark.y * height)
                    landmarks_list.append(landmark)
                    hand_x_positions.append(px)
                    hand_y_positions.append(py)

                # bounding box da mão
                x1, y1, x2, y2 = min(hand_x_positions), min(
                    hand_y_positions), max(hand_x_positions), max(hand_y_positions)

                x1_pad = max(0, x1 - padding)
                y1_pad = max(0, y1 - padding)
                x2_pad = min(width, x2 + padding)
                y2_pad = min(height, y2 + padding)

                # if gesture_cv(landmarks_list) or gesture_the_l(landmarks_list) or gesture_C(landmarks_list):
                #     roi = frame[y1_pad:y2_pad, x1_pad:x2_pad]
                #     blur = cv2.GaussianBlur(roi, (55, 55), 1000)
                #     frame[y1_pad:y2_pad, x1_pad:x2_pad] = blur

                #     cv2.putText(frame, text, (x1_pad, y1_pad),
                #                 font, font_scale, color, thickness)

                # Mosaico
                if gesture_v_c(landmarks_list) or gesture_the_l(landmarks_list) or gesture_C(landmarks_list):
                    roi = frame[y1_pad:y2_pad, x1_pad:x2_pad]
                    # --- Mosaico ---
                    block_size = 30  # Ajuste conforme o nível de pixelização desejado
                    h, w = roi.shape[:2]
                    temp = cv2.resize(roi, (w // block_size, h //
                                            block_size), interpolation=cv2.INTER_LINEAR)
                    mosaic = cv2.resize(
                        temp, (w, h), interpolation=cv2.INTER_NEAREST)

                    frame[y1_pad:y2_pad, x1_pad:x2_pad] = mosaic

                    cv2.putText(frame, text, (x1_pad, y1_pad),
                                font, font_scale, color, thickness)

                # # opcional: desenhar landmarks
                # mp_drawing.draw_landmarks(
                #     frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        cv2.imshow("Detector de Gestos", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()
