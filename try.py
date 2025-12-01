from keras.models import model_from_json
import cv2
import numpy as np
import time

# Load model
json_file = open("D:/Python/yolov8 (2)/SpeakHands/Project/signlanguagedetectionmodel.json", "r")
model_json = json_file.read()
json_file.close()
model = model_from_json(model_json)
model.load_weights("D:/Python/yolov8 (2)/SpeakHands/Project/signlanguagedetectionmodel.h5")

# Preprocess
def extract_features(image):
    feature = np.array(image)
    feature = feature.reshape(1, 48, 48, 3)
    return feature / 255.0

# Labels
label = ['B', 'Blank', 'D', 'F', 'H', 'Hello', 'No', 'Thanks', 'V', 'VeryGood', 'Yes']

# Video
cap = cv2.VideoCapture(0)

# Vars
word_list = []  # list of (word, x_position)
full_caption_text = []  # complete history of words
scroll_speed = 10
last_prediction = ""
last_time = time.time()
font = cv2.FONT_HERSHEY_SIMPLEX
font_scale = 1
font_thickness = 2

while True:
    _, frame = cap.read()
    cv2.rectangle(frame, (0, 40), (300, 300), (0, 165, 255), 1)

    # Preprocess input
    crop = frame[40:300, 0:300]
    crop = cv2.resize(crop, (48, 48))
    crop = extract_features(crop)

    # Predict
    pred = model.predict(crop)
    prediction_label = label[pred.argmax()]
    confidence = np.max(pred)
    current_time = time.time()

    # Add new word if stable for 1 sec and not duplicate
    if prediction_label == last_prediction and (current_time - last_time) > 1:
        if prediction_label == 'Blank':
            if len(full_caption_text) == 0 or full_caption_text[-1] != ' ':
                word_list.append([' ', frame.shape[1]])
                full_caption_text.append(' ')
                last_time = current_time
        else:
            if len(full_caption_text) == 0 or full_caption_text[-1] != prediction_label:
                word_list.append([prediction_label, frame.shape[1]])
                full_caption_text.append(prediction_label)
                last_time = current_time
    elif prediction_label != last_prediction:
        last_time = current_time

    last_prediction = prediction_label

    # Draw background
    cv2.rectangle(frame, (0, 0), (640, 40), (0, 140, 255), -1)

    # Draw scrolling text
    new_word_list = []
    min_gap = 20

    for i, (word, x) in enumerate(word_list):
        x -= scroll_speed
        word_width = cv2.getTextSize(word, font, font_scale, font_thickness)[0][0]

        if i > 0:
            prev_word, prev_x = word_list[i - 1]
            prev_width = cv2.getTextSize(prev_word, font, font_scale, font_thickness)[0][0]
            if x < prev_x + prev_width + min_gap:
                x = prev_x + prev_width + min_gap

        if x + word_width > 0:
            new_word_list.append([word, x])
            cv2.putText(frame, word, (x, 30), font, font_scale, (255,255,255), font_thickness, cv2.LINE_AA)

    word_list = new_word_list

    # show prediction
    if prediction_label.lower() != 'blank':
        accu = "{:.2f}".format(confidence * 100)
        cv2.putText(frame, f'{prediction_label} {accu}%', (320, 300), font, 0.8, (0,255,0), 2)

    cv2.imshow("Sign Language Detection", frame)

    key = cv2.waitKey(27)
    if key == ord('c'):
        word_list.clear()
        full_caption_text.clear()
    elif key == ord('s'):
        sentence = ''.join(full_caption_text).strip()
        with open("captions.txt", "w", encoding='utf-8') as f:
            f.write(sentence)
        print("Full caption saved to captions.txt")
    elif key == 27:
        break

cap.release()
cv2.destroyAllWindows()
