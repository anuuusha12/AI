from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import base64
import re
import io
import threading
import pyttsx3
import numpy as np
import cv2
import gesture_server

app = Flask(__name__, template_folder='../templates', static_folder='static')
CORS(app)

# TTS engine (single instance)
tts_engine = pyttsx3.init()

LANGUAGES = ["Word Gestures", "ASL", "BSL (One Hand)", "BSL (Two Hands)", "ISL"]

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/contact')
def contact():
    return render_template('contact.html')

@app.route('/api/languages')
def api_languages():
    return jsonify(LANGUAGES)

@app.route('/api/load-model', methods=['POST'])
def api_load_model():
    data = request.get_json() or {}
    lang = data.get('language')
    if not lang:
        return jsonify({'success': False, 'message': 'Missing language'}), 400
    try:
        gesture_server.load_selected_model(lang)
        return jsonify({'success': True, 'language': lang})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500

@app.route('/api/set-threshold', methods=['POST'])
def api_set_threshold():
    data = request.get_json() or {}
    threshold = data.get('threshold')
    try:
        gesture_server.confidence_threshold = float(threshold)
        return jsonify({'success': True, 'threshold': gesture_server.confidence_threshold})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 400

def _decode_data_url(data_url):
    """Decode a data URL (data:image/...;base64,...) to bytes."""
    m = re.match(r'data:(image/\w+);base64,(.+)', data_url)
    if not m:
        raise ValueError('Invalid data URL')
    base64_data = m.group(2)
    return base64.b64decode(base64_data)

@app.route('/api/detect-gesture', methods=['POST'])
def api_detect_gesture():
    try:
        data = request.get_json() or {}
        img_data = data.get('image')
        if not img_data:
            return jsonify({'success': False, 'message': 'No image provided'}), 400

        img_bytes = _decode_data_url(img_data)
        np_arr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame is None:
            return jsonify({'success': False, 'message': 'Could not decode image'}), 400

        annotated, prediction_text = gesture_server.process_bgr_frame(frame)

        # Parse prediction_text to structured fields
        hand_detected = False
        gesture = None
        confidence = 0.0

        if prediction_text is None:
            prediction_text = ''

        if 'No hand detected' in prediction_text or 'Model not loaded' in prediction_text:
            hand_detected = False
        else:
            hand_detected = True
            # Try to extract "Detected: label (0.85)" pattern
            m = re.search(r'Detected: \s*([^\(]+)\s*(?:\((0?\.\d+|1(?:\.0+)?)\))?', prediction_text)
            if m:
                gesture = m.group(1).strip()
                conf_str = m.group(2)
                if conf_str:
                    try:
                        confidence = float(conf_str)
                    except:
                        confidence = 0.0

        response = {
            'success': True,
            'hand_detected': hand_detected,
            'gesture': gesture,
            'confidence': confidence,
            'raw': prediction_text
        }

        return jsonify(response)
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500

@app.route('/api/speak', methods=['POST'])
def api_speak():
    data = request.get_json() or {}
    text = data.get('text', '')
    if not text.strip():
        return jsonify({'success': False, 'message': 'No text provided'}), 400

    def _speak(text_to_speak):
        try:
            tts_engine.say(text_to_speak)
            tts_engine.runAndWait()
        except Exception as e:
            print('TTS error:', e)

    threading.Thread(target=_speak, args=(text,)).start()
    return jsonify({'success': True})

if __name__ == '__main__':
    # Run on localhost:5000
    app.run(host='0.0.0.0', port=5000, debug=True, threaded=True)
