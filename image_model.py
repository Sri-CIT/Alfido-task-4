import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.models import Sequential


dataset_path = "dataset"   
import os

print("Path exists:", os.path.exists(dataset_path))
print("Folders:", os.listdir(dataset_path))



datagen = ImageDataGenerator(
    rescale=1/255.0,
    validation_split=0.2      


train_data = datagen.flow_from_directory(
    dataset_path,
    target_size=(224, 224),
    batch_size=32,
    class_mode="categorical",
    subset="training"
)


val_data = datagen.flow_from_directory(
    dataset_path,
    target_size=(224, 224),
    batch_size=32,
    class_mode="categorical",
    subset="validation"
)


model = Sequential([
    Flatten(input_shape=(224, 224, 3)),
    Dense(256, activation='relu'),
    Dense(128, activation='relu'),
    Dense(train_data.num_classes, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])


history = model.fit(train_data, validation_data=val_data, epochs=10)


model.save("emotion_model.h5")

print("Model Trained & Saved Successfully!")
print("Labels:", train_data.class_indices)
