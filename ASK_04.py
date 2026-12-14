import numpy as np
import tensorflow as tf
from sklearn.neighbors import KNeighborsClassifier
from tensorflow.keras import layers, models
import time
from sklearn.metrics import f1_score, accuracy_score,confusion_matrix
import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt
from random import randint

start_total=time.time()

EMB_DIM = [150,300]
K = 3
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar100.load_data(label_mode='fine') # κατεβαζουμε μονο μια φορα
                                                                                               # και μετα επιλεγουμε τυχαία.

c150=[]
c150n=[]
fc150=[]
fcN150=[]
fc2_150=[]
fc2N_150=[]

c300=[]
c300n=[]
fc300=[]
fcN300=[]
fc2_300=[]
fc2N_300=[]

for dim in EMB_DIM:
    selected_classes = np.random.choice(np.arange(0, 100), size=10, replace=False)
    mask_train = np.isin(y_train, selected_classes)
    x_tr = x_train[mask_train[:, 0]]
    y_tr = y_train[mask_train[:, 0]]

    mask_test = np.isin(y_test, selected_classes)
    x_te = x_test[mask_test[:, 0]]
    y_te = y_test[mask_test[:, 0]]

    y_tr = y_tr.ravel()
    y_te = y_te.ravel()

    x_tr = x_tr.astype('float32') / 255.0
    x_te = x_te.astype('float32') / 255.0

    startc=time.time()
    # =================================================================
    input_img = layers.Input(shape=(32, 32, 3))
    x = layers.Conv2D(64, 3, activation='relu', padding='same')(input_img)
    x = layers.MaxPooling2D(2, padding='same')(x)
    x = layers.Conv2D(128, 3, activation='relu', padding='same')(x)
    x = layers.MaxPooling2D(2, padding='same')(x)
    x = layers.Conv2D(256, 3, activation='relu', padding='same')(x)
    x = layers.Flatten()(x)
    latent = layers.Dense(dim)(x)
    latent_norm = layers.Lambda(lambda t: tf.math.l2_normalize(t, axis=1))(latent)
    x = layers.Dense(8 * 8 * 256, activation='relu')(latent)
    x = layers.Reshape((8, 8, 256))(x)
    x = layers.Conv2DTranspose(128, 3, strides=2, padding='same', activation='relu')(x)
    x = layers.Conv2DTranspose(64, 3, strides=2, padding='same', activation='relu')(x)
    decoded = layers.Conv2D(3, 3, activation='sigmoid', padding='same')(x)
    autoencoder = models.Model(input_img, decoded)
    autoencoder.compile(optimizer='adam', loss='mse')
    autoencoder.summary()
    autoencoder.fit(x_tr, x_tr, epochs=25, batch_size=64,
                    shuffle=True,
                    validation_data=(x_te, x_te))
    encoder = models.Model(input_img, latent_norm)

    encoder_x=models.Model(input_img, latent)
    # =================================================================================

    x_train_emb_c = encoder.predict(x_tr)
    x_test_emb_c = encoder.predict(x_te)

    x_train_emb_c_x = encoder_x.predict(x_tr)
    x_test_emb_c_x = encoder_x.predict(x_te)

    knnc_x = KNeighborsClassifier(n_neighbors=3, metric='euclidean')
    knnc_x.fit(x_train_emb_c_x, y_tr)
    y_pred_c_x = knnc_x.predict(x_test_emb_c_x)
    acc_c_x = accuracy_score(y_te, y_pred_c_x)
    AC_c_x = round(acc_c_x, 2)
    f1_c_x = f1_score(y_te, y_pred_c_x, average='macro')
    F1s_x=round(f1_c_x, 2)

    knnc = KNeighborsClassifier(n_neighbors=3, metric='euclidean')
    knnc.fit(x_train_emb_c, y_tr)
    y_pred_c = knnc.predict(x_test_emb_c)
    acc_c = accuracy_score(y_te, y_pred_c)
    AC_c = round(acc_c, 2)
    f1_c = f1_score(y_te, y_pred_c, average='macro')
    F1s=round(f1_c, 2)
    endc=time.time()
    Tc=round((endc-startc)/60,2)

    cm = confusion_matrix(y_te, y_pred_c)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('cnn Confusion Matrix')
    plt.savefig(f'cnn_confusion{dim}.png')
    plt.close()

    # ================================================================
    # ==============================||  fc1 ||==================================
    startfc = time.time()

    input_img_fc = layers.Input(shape=(32, 32, 3))
    x_fc = layers.Flatten()(input_img_fc)
    x_fc = layers.Dense(1024, activation='relu')(x_fc)
    x_fc = layers.Dense(512, activation='relu')(x_fc)
    x_fc = layers.Dense(256, activation='relu')(x_fc)
    latent_fc = layers.Dense(dim)(x_fc)
    latent_fc_n = layers.Lambda(lambda t: tf.math.l2_normalize(t, axis=1))(latent_fc)
    x_fc = layers.Dense(256, activation='relu')(latent_fc)
    x_fc = layers.Dense(512, activation='relu')(x_fc)
    x_fc = layers.Dense(1024, activation='relu')(x_fc)
    x_fc = layers.Dense(32 * 32 * 3, activation='sigmoid')(x_fc)
    decoded_fc = layers.Reshape((32, 32, 3))(x_fc)
    autoencoder_fc = models.Model(input_img_fc, decoded_fc)
    autoencoder_fc.compile(optimizer='adam', loss='mse')
    autoencoder_fc.summary()
    autoencoder_fc.fit(x_tr, x_tr, epochs=25, batch_size=64, shuffle=True,
                       validation_data=(x_te, x_te))
    encoder_fc = models.Model(input_img_fc, latent_fc)       #  μη κανονικοποιημενος
    encoder_fc_n = models.Model(input_img_fc, latent_fc_n)   #    κανονικοποιημένος

    x_train_emb_fc = encoder_fc.predict(x_tr)
    x_train_emb_fc_n = encoder_fc_n.predict(x_tr)
    x_test_emb_fc = encoder_fc.predict(x_te)
    x_test_emb_fc_n = encoder_fc_n.predict(x_te)

    knnfc = KNeighborsClassifier(n_neighbors=3, metric='euclidean')
    knnfc.fit(x_train_emb_fc, y_tr)
    y_pred_fc = knnfc.predict(x_test_emb_fc)
    acc_fc = accuracy_score(y_te, y_pred_fc)
    AC_fc = round(acc_fc, 2)
    f1_fc = f1_score(y_te, y_pred_fc, average='macro')
    F1fs = round(f1_fc, 2)

    #-----fc1_n
    knnfc.fit(x_train_emb_fc_n, y_tr)
    y_pred_fc_n = knnfc.predict(x_test_emb_fc_n)
    acc_fc_n = accuracy_score(y_te, y_pred_fc_n)
    AC_fcn = round(acc_fc_n, 2)
    f1_fc_n = f1_score(y_te, y_pred_fc_n, average='macro')
    F1fsn = round(f1_fc_n, 2)
    #-----



    cm = confusion_matrix(y_te, y_pred_fc)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('fc Confusion Matrix')
    plt.savefig(f'fc_confusion{dim}.png')
    plt.close()
    endfc=time.time()
    Tfc=round((endfc-startfc)/60,2)


    # ========================================================================
    # ======================||  fc2  ||========================================

    startfc2 = time.time()

    input_img_fc2 = layers.Input(shape=(32, 32, 3))
    x_fc2 = layers.Flatten()(input_img_fc2)
    x_fc2 = layers.Dense(2048, activation='relu')(x_fc2)
    x_fc2 = layers.Dense(1024, activation='sigmoid')(x_fc2)
    x_fc2 = layers.Dense(512, activation='relu')(x_fc2)
    latent_fc2 = layers.Dense(dim)(x_fc2)
    latent_fc_2n = layers.Lambda(lambda t: tf.math.l2_normalize(t, axis=1))(latent_fc2)
    x_fc2 = layers.Dense(512, activation='relu')(latent_fc2)
    x_fc2 = layers.Dense(1024, activation='sigmoid')(x_fc2)
    x_fc2 = layers.Dense(2048, activation='relu')(x_fc2)
    x_fc2 = layers.Dense(32 * 32 * 3, activation='sigmoid')(x_fc2)
    decoded_fc2 = layers.Reshape((32, 32, 3))(x_fc2)





    autoencoder_fc2 = models.Model(input_img_fc2, decoded_fc2)
    autoencoder_fc2.compile(optimizer='adam', loss='mse')
    autoencoder_fc2.summary()
    autoencoder_fc2.fit(x_tr, x_tr, epochs=25, batch_size=64, shuffle=True,
                       validation_data=(x_te, x_te))
    encoder_fc2= models.Model(input_img_fc2, latent_fc2)
    encoder_fc2n= models.Model(input_img_fc2, latent_fc_2n)

    x_train_emb_fc2 = encoder_fc2.predict(x_tr)
    x_test_emb_fc2 = encoder_fc2.predict(x_te)

    x_train_emb_fc2n = encoder_fc2n.predict(x_tr)
    x_test_emb_fc2n = encoder_fc2n.predict(x_te)


    knnfc2 = KNeighborsClassifier(n_neighbors=3, metric='euclidean')
    knnfc2.fit(x_train_emb_fc2, y_tr)
    y_pred_fc2 = knnfc2.predict(x_test_emb_fc2)
    acc_fc2 = accuracy_score(y_te, y_pred_fc2)
    AC_fc2 = round(acc_fc2, 2)
    f1_fc2 = f1_score(y_te, y_pred_fc2, average='macro')
    F1fs2 = round(f1_fc2, 2)

    #-----
    knnfc2n = KNeighborsClassifier(n_neighbors=3, metric='euclidean')
    knnfc2n.fit(x_train_emb_fc2n, y_tr)
    y_pred_fc2n = knnfc2n.predict(x_test_emb_fc2n)
    acc_fc2n = accuracy_score(y_te, y_pred_fc2n)
    AC_fc2n = round(acc_fc2n, 2)
    f1_fc2n = f1_score(y_te, y_pred_fc2n, average='macro')
    F1fs2n = round(f1_fc2n, 2)
    #------




    cm = confusion_matrix(y_te, y_pred_fc2)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('fc2 Confusion Matrix')
    plt.savefig(f'fc2_confusion{dim}.png')
    plt.close()
    endfc2 = time.time()
    Tfc2 = round((endfc2 - startfc2) / 60, 2)

    # -----------------------------------------------------------------------

    n = randint(0, len(x_te) - 1)
    img = x_te[n:n + 1]

    recon_cnn = autoencoder.predict(img)
    recon_fc = autoencoder_fc.predict(img)
    recon_fc2 = autoencoder_fc2.predict(img)

    plt.figure(figsize=(8, 8))

    plt.subplot(2, 2, 1)
    plt.imshow(img[0])
    plt.title('Original')
    plt.axis('off')

    plt.subplot(2, 2, 2)
    plt.imshow(recon_cnn[0])
    plt.title('CNN AE')
    plt.axis('off')

    plt.subplot(2, 2, 3)
    plt.imshow(recon_fc[0])
    plt.title('FC AE')
    plt.axis('off')

    plt.subplot(2, 2, 4)
    plt.imshow(recon_fc2[0])
    plt.title('FC AE 2')
    plt.axis('off')

    plt.tight_layout()
    plt.savefig(f'plt_{dim}.png')
    plt.close()

    if dim==150:
        c150n.extend([AC_c, F1s, Tc])
        c150.extend([AC_c_x, F1s_x, Tc])
        fc150.extend([AC_fc,F1fs,Tfc])#
        fcN150.extend([AC_fcn,F1fsn,Tfc])
        fc2_150.extend([AC_fc2, F1fs2, Tfc2])
        fc2N_150.extend([AC_fc2n, F1fs2n, Tfc2])
    else:
        c300.extend([AC_c_x, F1s_x, Tc])
        c300n.extend([AC_c, F1s, Tc])
        fc300.extend([AC_fc, F1fs, Tfc])
        fcN300.extend([AC_fcn,F1fsn,Tfc])
        fc2_300.extend([AC_fc2, F1fs2, Tfc2])
        fc2N_300.extend([AC_fc2n, F1fs2n, Tfc2])

df = pd.DataFrame({'c150':c150,'cn150': c150n, 'fc150': fc150, 'fcN150':fcN150 , 'fc2_150': fc2_150 , 'fc2N_150': fc2N_150,
                     'c300':c300 ,'c300n': c300n, 'fc300': fc300, 'fcN300':fcN300, 'fc2_300': fc2_300, 'fc2N_300':fc2N_300})
# df.to_csv('Results_04.csv', index=False)

df_T = df.T.reset_index()

df_T.columns = ['names', 'accuracy', 'f1_score', 'time']

# Αποθήκευση στο CSV
df_T.to_csv('Results_04_transposed.csv', index=False)



# ================= CNN =================
print(f'Μοντελο cnn cnn  με dim (embedded space) = 150')
print(f'χρονος = {c150[2]}')
print(f'accuracy = {c150[0]}')
print(f'f1-score = {c150[1]}')

print(f'Μοντελο cnn  με dim (embedded space) = 300')
print(f'χρονος = {c300[2]}')
print(f'accuracy = {c300[0]}')
print(f'f1-score = {c300[1]}')

print('')
print('')
# ================= CNN =================
print(f'Μοντελο cnn cnn (normalized) με dim (embedded space) = 150')
print(f'χρονος = {c150n[2]}')
print(f'accuracy = {c150n[0]}')
print(f'f1-score = {c150n[1]}')

print(f'Μοντελο cnn (normalized) με dim (embedded space) = 300')
print(f'χρονος = {c300n[2]}')
print(f'accuracy = {c300n[0]}')
print(f'f1-score = {c300n[1]}')

print('')
print('')

# ================= FC2 =================
print(f'Μοντελο fully connected 2 με dim (embedded space) = 150')
print(f'χρονος = {fc2_150[2]}')
print(f'accuracy = {fc2_150[0]}')
print(f'f1-score = {fc2_150[1]}')

print(f'Μοντελο fully connected 2 με dim (embedded space) = 300')
print(f'χρονος = {fc2_300[2]}')
print(f'accuracy = {fc2_300[0]}')
print(f'f1-score = {fc2_300[1]}')

print('')
print('')
# ================= FC2 NORMALIZED =================
print(f'Μοντελο fully connected 2 (normalized) με dim (embedded space) = 150')
print(f'χρονος = {fc2N_150[2]}')
print(f'accuracy = {fc2N_150[0]}')
print(f'f1-score = {fc2N_150[1]}')

print(f'Μοντελο fully connected 2 (normalized) με dim (embedded space) = 300')
print(f'χρονος = {fc2N_300[2]}')
print(f'accuracy = {fc2N_300[0]}')
print(f'f1-score = {fc2N_300[1]}')

print('')
print('')

# ================= FC1 =================
print(f'Μοντελο fully connected με dim (embedded space) = 150')
print(f'χρονος = {fc150[2]}')
print(f'accuracy = {fc150[0]}')
print(f'f1-score = {fc150[1]}')

print(f'Μοντελο fully connected με dim (embedded space) = 300')
print(f'χρονος = {fc300[2]}')
print(f'accuracy = {fc300[0]}')
print(f'f1-score = {fc300[1]}')

print('')

print('')
# ================= FC1 NORMALIZED =================
print(f'Μοντελο fully connected (normalized) με dim (embedded space) = 150')
print(f'χρονος = {fcN150[2]}')
print(f'accuracy = {fcN150[0]}')
print(f'f1-score = {fcN150[1]}')

print(f'Μοντελο fully connected (normalized) με dim (embedded space) = 300')
print(f'χρονος = {fcN300[2]}')
print(f'accuracy = {fcN300[0]}')
print(f'f1-score = {fcN300[1]}')






end_total=time.time()
Total=round((end_total-start_total)/60,3)
print(f'it took {Total} minutes')

