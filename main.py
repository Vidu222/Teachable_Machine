from keras.models import load_model  # TensorFlow is required for Keras to work
import cv2  # Install opencv-python
import numpy as np
import os
import time

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# Disable scientific notation for clarity
np.set_printoptions(suppress=True)

# Load the model
model = load_model("keras_Model.h5", compile=False)

# Load the labels
class_names = open("labels.txt", "r").readlines()

# CAMERA can be 0 or 1 based on default camera of your computer
camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # use CAP_DSHOW on Windows

while True:
    # Grab the webcamera's image
    ret, image = camera.read()

    # If frame not grabbed, skip this loop iteration
    if not ret:
        print("❌ Failed to grab frame from camera. Trying again...")
        continue

    # Resize the raw image into (224-height,224-width) pixels
    image_resized = cv2.resize(image, (224, 224), interpolation=cv2.INTER_AREA)

    # Show the image in a window
    cv2.imshow("Webcam Image", image_resized)

    # Make the image a numpy array and reshape it to the model’s input shape
    input_image = np.asarray(image_resized, dtype=np.float32).reshape(1, 224, 224, 3)

    # Normalize the image array
    input_image = (input_image / 127.5) - 1

    # Predict with the model
    prediction = model.predict(input_image)
    index = np.argmax(prediction)
    class_name = class_names[index]
    confidence_score = prediction[0][index]

    # Print prediction and confidence score
    print("Class:", class_name[2:], end="")
    print("Confidence Score:", str(np.round(confidence_score * 100))[:-2], "%")
    time.sleep(1)

    # Listen to the keyboard for presses
    keyboard_input = cv2.waitKey(1)

    # 27 is the ASCII code for ESC key
    if keyboard_input == 27:
        break

camera.release()
cv2.destroyAllWindows()
