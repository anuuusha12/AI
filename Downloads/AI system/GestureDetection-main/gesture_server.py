import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model
import joblib

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=2)

# Model and labels
model = None
LABELS = []
selected_language = "Word Gestures"
confidence_threshold = 0.7

label_to_number = {
    'One - 1': '1',
    'Two - 2': '2',
    'Three - 3': '3',
    'Four - 4': '4',
    'Five - 5': '5',
    'Six - 6': '6',
    'Seven - 7': '7',
    'Eight - 8': '8',
    'Nine - 9': '9',
    'Ten - 10': '10',
    'Zero - 0': '0',
    'A - a': 'A',
    'B - b': 'B',
    'C - c': 'C',
    'D - d': 'D',
    'E - e': 'E',
    'F - f': 'F',
    'G - g': 'G',
    'H - h': 'H',
    'I - i': 'I',
    'J - j': 'J',
    'K - k': 'K',
    'L - l': 'L',
    'M - m': 'M',
    'N - n': 'N',
    'O - o': 'O',
    'P - p': 'P',
    'Q - q': 'Q',
    'R - r': 'R',
    'S - s': 'S',
    'T - t': 'T',
    'U - u': 'U',
    'V - v': 'V',
    'W - w': 'W',
    'X - x': 'X',
    'Y - y': 'Y',
    'Z - z': 'Z',
    'space': ' ',
    'nothing': ''
}


def load_selected_model(lang):
    global model, LABELS, selected_language
    selected_language = lang
    try:
        if lang == "ASL":
            model = load_model("model/asl_cnn_model.h5")
            LABELS = ['A','B','C','D','E','F','G','H','I','J','K','L','M','N','O','P','Q','R','S','T','U','V','W','X','Y','Z','del','nothing','space']
        elif lang == "ISL":
            model = load_model("model/isl_cnn_model.h5")
            LABELS = ['1','2','3','4','5','6','7','8','9','A','B','C','D','E','F','G','H','I','J','K','L','M','N','O','P','Q','R','S','T','U','V','W','X','Y','Z']
        elif lang == "BSL (One Hand)":
            model = joblib.load("model/bsl_one_hand_model.pkl")
            LABELS = model.classes_.tolist()
        elif lang == "BSL (Two Hands)":
            model = joblib.load("model/bsl_two_hand_model.pkl")
            LABELS = model.classes_.tolist()
        elif lang == "Word Gestures":
            model = load_model("model/word_gesture_model.h5")
            LABELS = ['Cool','Good Bye','Good Luck','Got it','Hi','I Love You','Love','Okay','Perfect','Salute','Stop','Strong','Thumbs up','Victory','Wait','Wait a minute','Walk']
    except Exception as e:
        print(f"Error loading model {lang}: {e}")
        model = None
        LABELS = []


# Load default model at import
load_selected_model(selected_language)


def process_bgr_frame(frame_bgr):
    """Process a single BGR image (numpy array). Returns (annotated_bgr_frame, prediction_text)."""
    global model, LABELS, confidence_threshold

    if model is None:
        return frame_bgr, "Model not loaded"

    image_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    result = hands.process(image_rgb)

    prediction_text = ""
    hand_detected = False

    if result.multi_hand_landmarks:
        hand_detected = True
        landmarks = []
        x_list = []
        y_list = []

        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame_bgr, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            for lm in hand_landmarks.landmark:
                h, w, _ = frame_bgr.shape
                x, y = int(lm.x * w), int(lm.y * h)
                x_list.append(x)
                y_list.append(y)
                landmarks.extend([lm.x, lm.y, lm.z])

        if x_list and y_list:
            x_min, x_max = min(x_list), max(x_list)
            y_min, y_max = min(y_list), max(y_list)
            padding = 20
            x_min = max(0, x_min - padding)
            y_min = max(0, y_min - padding)
            x_max = min(frame_bgr.shape[1], x_max + padding)
            y_max = min(frame_bgr.shape[0], y_max + padding)
            cv2.rectangle(frame_bgr, (x_min, y_min), (x_max, y_max), (74,195,139), 2)

        n_points = len(landmarks)

        if selected_language.startswith("BSL"):
            expected = 63 if selected_language == "BSL (One Hand)" else 126
            if n_points == expected and hasattr(model, 'predict'):
                predicted = model.predict([landmarks])[0]
                mapped = label_to_number.get(predicted, predicted)
                prediction_text = f"Detected: {mapped}"
        elif selected_language == "Word Gestures":
            if n_points == 63 and hasattr(model, 'predict'):
                prediction = model.predict(np.array([landmarks]))[0]
                predicted_index = int(np.argmax(prediction))
                confidence = float(prediction[predicted_index])
                if confidence >= confidence_threshold:
                    if 0 <= predicted_index < len(LABELS):
                        predicted_label = LABELS[predicted_index]
                        prediction_text = f"Detected: {predicted_label} ({confidence:.2f})"
                    else:
                        prediction_text = f"Invalid index: {predicted_index}"
                else:
                    prediction_text = f"Low confidence: {confidence:.2f}"
        else:
            if n_points == 63 and hasattr(model, 'predict'):
                prediction = model.predict(np.array([landmarks]))[0]
                predicted_index = int(np.argmax(prediction))
                confidence = float(prediction[predicted_index])
                if confidence >= confidence_threshold:
                    if 0 <= predicted_index < len(LABELS):
                        predicted_label = LABELS[predicted_index]
                        mapped = label_to_number.get(predicted_label, predicted_label)
                        prediction_text = f"Detected: {mapped} ({confidence:.2f})"
                    else:
                        prediction_text = f"Invalid index: {predicted_index}"
                else:
                    prediction_text = f"Low confidence: {confidence:.2f}"

    else:
        prediction_text = "No hand detected"

    return frame_bgr, prediction_text
