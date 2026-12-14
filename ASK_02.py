import numpy as np
import tensorflow as tf
from sklearn.neighbors import KNeighborsClassifier
from tensorflow.keras import layers, models
import time
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.metrics import f1_score, accuracy_score,confusion_matrix
import seaborn as sns
import pandas as pd

start=time.time()


EMB_DIM = 150
K = 3
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar100.load_data(label_mode='fine')

print("Σχήμα x_train:", x_train.shape)
print("Σχήμα y_train:", y_train.shape)
print("Σχήμα x_test:", x_test.shape)
print("Σχήμα y_test:", y_test.shape)

ACC1=[]
F1=[]
for i in range(1,6):
    selected_classes = np.random.choice(np.arange(1, 101), size=10, replace=False)
    mask_train = np.isin(y_train, selected_classes)
    x_tr_f = x_train[mask_train[:, 0]]
    y_tr_f = y_train[mask_train[:, 0]]

    mask_test = np.isin(y_test, selected_classes)
    x_te_f = x_test[mask_test[:, 0]]
    y_te_f = y_test[mask_test[:, 0]]


    x_tr_f = x_tr_f.astype('float32') / 255.0
    x_te_f = x_te_f.astype('float32') / 255.0



    input_img = layers.Input(shape=(32, 32, 3))
    x = layers.Conv2D(64, 3, activation='relu', padding='same')(input_img)
    x = layers.MaxPooling2D(2, padding='same')(x)
    x = layers.Conv2D(128, 3, activation='relu', padding='same')(x)
    x = layers.MaxPooling2D(2, padding='same')(x)
    x = layers.Conv2D(256, 3, activation='relu', padding='same')(x)
    x = layers.Flatten()(x)
    latent = layers.Dense(EMB_DIM)(x)

    latent_norm = layers.Lambda(lambda t: tf.math.l2_normalize(t, axis=1))(latent)

    x = layers.Dense(8 * 8 * 256, activation='relu')(latent)
    x = layers.Reshape((8, 8, 256))(x)
    x = layers.Conv2DTranspose(128, 3, strides=2, padding='same', activation='relu')(x)
    x = layers.Conv2DTranspose(64, 3, strides=2, padding='same', activation='relu')(x)
    decoded = layers.Conv2D(3, 3, activation='sigmoid', padding='same')(x)

    autoencoder = models.Model(input_img, decoded)
    autoencoder.compile(optimizer='adam', loss='mse')
    autoencoder.summary()

    autoencoder.fit(x_tr_f, x_tr_f, epochs=30, batch_size=64,
                    shuffle=True,
                    validation_data=(x_te_f, x_te_f))
    encoder = models.Model(input_img, latent_norm)

    x_train_emb = encoder.predict(x_tr_f)
    x_test_emb = encoder.predict(x_te_f)
    knn = KNeighborsClassifier(n_neighbors=K, metric='euclidean')
    knn.fit(x_train_emb, y_tr_f)
    y_pred = knn.predict(x_test_emb)
    acc = accuracy_score(y_te_f, y_pred)
    f1s= f1_score(y_te_f, y_pred, average='macro')
    F1_s=round(f1s,2)
    AC = round(acc, 2)
    ACC1.append(acc)
    F1.append(F1_s)
    print(f"Ακρίβεια στο test set: {AC}")

    knn2 = KNeighborsClassifier(n_neighbors=K, metric='euclidean')

    if i==5:
        pca = PCA(n_components=2)
        xd = pca.fit_transform(x_test_emb)
        plt.figure()
        scatter = plt.scatter(xd[:, 0], xd[:, 1], c=y_te_f, cmap='viridis')
        plt.title("PCA Visualization of Embeddings")
        plt.xlabel("PC1")
        plt.ylabel("PC2")
        plt.colorbar(scatter)

        tsne = TSNE(n_components=2, random_state=42)
        ctsne = tsne.fit_transform(x_test_emb)
        plt.figure()
        plt.scatter(ctsne[:, 0], ctsne[:, 1], c=y_te_f.ravel(), cmap='viridis')
        plt.colorbar()
        plt.title("t-SNE 2D of embeddings")
        plt.savefig("tsne2d_conv.png")

        cm = confusion_matrix(y_te_f,y_pred )
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.title(' Confusion Matrix')
        plt.savefig('conv_conf.png')
        plt.show()
        plt.close()

        x_tr_f_flat = x_tr_f.reshape(x_tr_f.shape[0], -1)
        x_te_f_flat = x_te_f.reshape(x_te_f.shape[0], -1)

        knns = KNeighborsClassifier(n_neighbors=K, metric='euclidean')
        knns.fit(x_tr_f_flat, y_tr_f)
        y_preds = knns.predict(x_te_f_flat)

        cm2 = confusion_matrix(y_te_f,y_preds )
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm2, annot=True, fmt='d', cmap='Blues')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.title(' Confusion Matrix')
        plt.savefig('baseline_conf.png')
        plt.show()
        plt.close()




print(ACC1)

print('')
print(F1)
print('')
meanacc=sum(ACC1) / float(len(ACC1))
print(f'  mean og accuracy is {meanacc} ' )


Stat=pd.DataFrame({'accuracy':ACC1,'f1-score': F1})
Stat.to_csv('Stat_cnn.csv')
print('')
print(f'αριθμος παραμέτρων του encoder : {encoder.count_params()}')

print('')
end=time.time()
T=round((end-start)/60,2)
print(f'it took {T} minutes')


