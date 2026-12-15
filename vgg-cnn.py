import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import VGG16

# 1. Load and prepare MNIST
(X_train, y_train), (X_test, y_test) = keras.datasets.mnist.load_data()
X_train = X_train.astype('float32') / 255.0
X_test = X_test.astype('float32') / 255.0

X_train = X_train.reshape(-1, 28, 28, 1)
X_test = X_test.reshape(-1, 28, 28, 1)

y_train = keras.utils.to_categorical(y_train, 10)
y_test = keras.utils.to_categorical(y_test, 10)

# 2. Custom CNN
cnn = keras.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(10, activation='softmax')
])
cnn.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
cnn.fit(X_train, y_train, epochs=5, batch_size=128, validation_split=0.1)
cnn_loss, cnn_acc = cnn.evaluate(X_test, y_test, verbose=0)

# 3. Prepare images for VGG16 (resize to 32x32 and convert to 3 channels)
def prepare_vgg(images):
    images = tf.image.resize(images, (32, 32))
    images = tf.image.grayscale_to_rgb(images)
    return images.numpy()

X_train_vgg = prepare_vgg(X_train[:10000])
X_test_vgg = prepare_vgg(X_test[:2000])

# 4. VGG16 Transfer Learning
base = VGG16(weights='imagenet', include_top=False, input_shape=(32,32,3))
base.trainable = False

vgg = keras.Sequential([
    base,
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(10, activation='softmax')
])
vgg.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
vgg.fit(X_train_vgg, y_train[:10000], epochs=5, batch_size=128, validation_split=0.1)
vgg_loss, vgg_acc = vgg.evaluate(X_test_vgg, y_test[:2000], verbose=0)

print("Custom CNN Acc:", round(cnn_acc, 4), "| VGG16 Acc:", round(vgg_acc, 4))