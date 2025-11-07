# ===================================================
#   EMOTION DETECTION – FULL TRAINER MODEL (CLEAN)
# ===================================================

import os
import numpy as np
import librosa
import soundfile as sf
import pickle
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical

# ===================================================
#   1. AUDIO FEATURE EXTRACTION
# ===================================================

def extract_mfcc(file_path, mfcc_num=40):
    try:
        y, sr = librosa.load(file_path, sr=None)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=mfcc_num)
        mfcc_mean = np.mean(mfcc.T, axis=0)
        return mfcc_mean
    except Exception as e:
        print(f"❌ Error extracting MFCC from {file_path}: {e}")
        return None

# ===================================================
#   2. AUDIO AUGMENTATION FUNCTIONS
# ===================================================

def add_noise(y):
    noise = np.random.randn(len(y))
    return y + 0.005 * noise

def shift_audio(y):
    shift_range = int(np.random.uniform(-5, 5))
    return np.roll(y, shift_range)

def change_pitch(y, sr):
    return librosa.effects.pitch_shift(y=y, sr=sr, n_steps=np.random.randint(-3, 4))

def change_speed(y):
    return librosa.effects.time_stretch(y, np.random.uniform(0.9, 1.1))


def extract_all_features(file_path, mfcc_num=40, augment=True):
    try:
        y, sr = librosa.load(file_path, sr=None)
    except:
        print(f"❌ Cannot load audio: {file_path}")
        return []

    features_list = []

    # ✅ Original
    mfcc = extract_mfcc(file_path, mfcc_num)
    if mfcc is not None:
        features_list.append(mfcc)

    if not augment:
        return features_list

    try:
        # ✅ Noise
        y1 = add_noise(y)
        mfcc1 = librosa.feature.mfcc(y=y1, sr=sr, n_mfcc=mfcc_num)
        features_list.append(np.mean(mfcc1.T, axis=0))

        # ✅ Time Shift
        y2 = shift_audio(y)
        mfcc2 = librosa.feature.mfcc(y=y2, sr=sr, n_mfcc=mfcc_num)
        features_list.append(np.mean(mfcc2.T, axis=0))

        # ✅ Pitch Change
        y3 = change_pitch(y, sr)
        mfcc3 = librosa.feature.mfcc(y=y3, sr=sr, n_mfcc=mfcc_num)
        features_list.append(np.mean(mfcc3.T, axis=0))

        # ✅ Speed Change
        y4 = change_speed(y)
        mfcc4 = librosa.feature.mfcc(y=y4, sr=sr, n_mfcc=mfcc_num)
        features_list.append(np.mean(mfcc4.T, axis=0))

    except Exception as e:
        print(f"⚠️ Augmentation failed ({file_path}): {e}")

    return features_list

# ===================================================
#   3. LOAD DATASET
# ===================================================

DATASET_PATH = r"C:\Users\yskk5\OneDrive\Desktop"   # ✅ Edit if needed

X = []
y = []

print("\n✅ Loading dataset...\n")

for file_name in os.listdir(DATASET_PATH):
    if file_name.endswith(".wav"):
        file_path = os.path.join(DATASET_PATH, file_name)

        # ✅ Validate RAVDESS naming
        parts = file_name.split("-")
        if len(parts) < 3:
            print(f"⚠️ Skipping invalid file: {file_name}")
            continue

        try:
            emotion_code = int(parts[2])
        except:
            print(f"⚠️ Invalid emotion code: {file_name}")
            continue

        # ✅ Extract features
        all_feats = extract_all_features(file_path, mfcc_num=40, augment=True)

        for f in all_feats:
            X.append(f)
            y.append(emotion_code)

print(f"\n✅ Total samples created (with augmentation): {len(X)}\n")

X = np.array(X)
y = np.array(y)

# ===================================================
#   4. PREPROCESS LABELS AND FEATURES
# ===================================================

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
y_cat = to_categorical(y_encoded)

# Save label encoder
np.save("label_encoder.npy", label_encoder.classes_)

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

# Split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_cat, test_size=0.2, random_state=42)

# ===================================================
#   5. BUILD MODEL
# ===================================================

model = Sequential([
    Dense(256, activation="relu", input_shape=(40,)),
    Dropout(0.3),
    Dense(128, activation="relu"),
    Dropout(0.3),
    Dense(64, activation="relu"),
    Dense(y_cat.shape[1], activation="softmax")
])

model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

lr = ReduceLROnPlateau(monitor="val_loss", patience=3, verbose=1, factor=0.5)

# ===================================================
#   6. TRAIN
# ===================================================

print("\n🚀 Training Started...\n")

history = model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=32,
    validation_split=0.2,
    callbacks=[lr],
    verbose=1
)

# ===================================================
#   7. EVALUATE AND SAVE
# ===================================================

loss, acc = model.evaluate(X_test, y_test)
print(f"\n✅ Test Accuracy: {acc*100:.2f}%")

model.save("emotion_model.h5")
print("\n✅ Model saved as emotion_model.h5\n")
