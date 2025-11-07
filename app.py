from flask import Flask, request
import os
import numpy as np
import librosa
from tensorflow.keras.models import load_model

# Initialize Flask app
app = Flask(__name__)

# Create uploads folder if not exists
UPLOAD_FOLDER = 'uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# Load the emotion model
model = load_model("emotion_model.h5")

# Emotion labels (adjust if your model uses a different order)
emotions = ['neutral', 'calm', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised']

@app.route('/')
def home():
    return '''
    <h2>🎙️ Emotion Detection API</h2>
    <form action="/predict" method="post" enctype="multipart/form-data">
        <input type="file" name="file">
        <input type="submit" value="Upload and Predict">
    </form>
    '''

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return '<p style="color:orange;">⚠️ No file uploaded!</p>'

    file = request.files['file']
    if file.filename == '':
        return '<p style="color:orange;">⚠️ No file selected!</p>'

    # Save uploaded file
    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)

    # Extract MFCC features
    try:
        y, sr = librosa.load(filepath, sr=None)
        mfcc = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40).T, axis=0)
        mfcc = mfcc.reshape(1, -1)

        # Make prediction
        prediction = model.predict(mfcc)
        predicted_class = np.argmax(prediction)
        predicted_emotion = emotions[predicted_class]

        return f'''
        <h3>✅ File "{file.filename}" received successfully!</h3>
        <h2>🎧 Predicted Emotion: {predicted_emotion}</h2>
        '''
    except Exception as e:
        return f"<p style='color:red;'>❌ Error while processing file: {str(e)}</p>"
    

if __name__ == '__main__':
    app.run(debug=True)
