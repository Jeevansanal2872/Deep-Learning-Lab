from tensorflow import keras
from tensorflow.keras import layers, regularizers
import matplotlib.pyplot as plt

# 1. Load, normalize, and flatten data
(X_train, y_train), (X_test, y_test) = keras.datasets.cifar10.load_data()
X_train = X_train.astype('float32') / 255.0
X_test = X_test.astype('float32') / 255.0

X_train = X_train.reshape(-1, 3072)
X_test = X_test.reshape(-1, 3072)

y_train = keras.utils.to_categorical(y_train, 10)
y_test = keras.utils.to_categorical(y_test, 10)

# 2. Function to build model
def build_model(init, use_dropout=False, use_l2=False):
    reg = regularizers.l2(0.001) if use_l2 else None

    model = keras.Sequential()
    model.add(layers.Dense(512, activation='relu', kernel_initializer=init, kernel_regularizer=reg, input_shape=(3072,)))
    if use_dropout:
        model.add(layers.Dropout(0.3))

    model.add(layers.Dense(256, activation='relu', kernel_initializer=init, kernel_regularizer=reg))
    if use_dropout:
        model.add(layers.Dropout(0.3))

    model.add(layers.Dense(128, activation='relu', kernel_initializer=init, kernel_regularizer=reg))
    if use_dropout:
        model.add(layers.Dropout(0.3))

    model.add(layers.Dense(10, activation='softmax'))
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

# 3. Four configurations
configs = {
    "Default": build_model('glorot_uniform'),
    "Xavier":  build_model('glorot_normal'),
    "Kaiming": build_model('he_normal'),
    "Kaiming+Drop+L2": build_model('he_normal', use_dropout=True, use_l2=True)
}

# 4. Train, evaluate, and plot
for name, model in configs.items():
    print("Training:", name)
    hist = model.fit(X_train, y_train, epochs=10, batch_size=128, validation_split=0.1, verbose=2)
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(name, "Test Accuracy:", round(acc, 4))
    plt.plot(hist.history['val_accuracy'], label=name)

plt.title("Validation Accuracy")
plt.legend()
plt.show()