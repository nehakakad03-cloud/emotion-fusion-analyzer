import os
import cv2
import numpy as np
from keras.utils import to_categorical
from sklearn.model_selection import train_test_split

# Define dataset path
DATASET_PATH = '../dataset/train'
emotion_labels = os.listdir(DATASET_PATH)  # auto-detects: ['Angry', 'Happy', ...]

data = []
labels = []

# Loop through each emotion folder
for idx, emotion in enumerate(emotion_labels):
    folder_path = os.path.join(DATASET_PATH, emotion)
    for img_file in os.listdir(folder_path):
        img_path = os.path.join(folder_path, img_file)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is not None:
            # Resize to 48x48 (standard size)
            img = cv2.resize(img, (48, 48))
            data.append(img)
            labels.append(idx)

print(f"✅ Loaded {len(data)} images from {len(emotion_labels)} classes.")
# Preprocess data
data = np.array(data).reshape(-1, 48, 48, 1)
data = data.astype('float32') / 255.0

labels = np.array(labels)
labels = to_categorical(labels, num_classes=len(emotion_labels))

# Split for training and validation
X_train, X_val, y_train, y_val = train_test_split(data, labels, test_size=0.2, random_state=42)

print(f"✅ Data ready: {X_train.shape[0]} train samples, {X_val.shape[0]} val samples")


from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

# Build CNN model
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(48,48,1)),
    MaxPooling2D(2,2),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(len(emotion_labels), activation='softmax')
])

# Compile
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Train the model
model.fit(X_train, y_train, epochs=25, validation_data=(X_val, y_val), batch_size=64)

# Save the trained model
model.save("emotion_model_custom.h5")

print("✅ Model training complete. Model saved as emotion_model_custom.h5")
   