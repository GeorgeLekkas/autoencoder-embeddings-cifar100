import torch
import clip
from PIL import Image
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras import layers, models
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import seaborn as sns
import time

start = time.time()
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

# ================== LOAD DATA ==================
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar100.load_data(label_mode='fine')

# ---- Select 10 random classes ----
selected_classes = np.random.choice(np.arange(100), size=10, replace=False)

mask_train = np.isin(y_train, selected_classes)
mask_test = np.isin(y_test, selected_classes)

x_tr_f = x_train[mask_train[:, 0]].astype('float32')
y_tr_f = y_train[mask_train[:, 0]]
x_te_f = x_test[mask_test[:, 0]].astype('float32')
y_te_f = y_test[mask_test[:, 0]]

del x_train, y_train, x_test, y_test, mask_train, mask_test, selected_classes   # ελευθερωση χωρου στην ραμ
tf.keras.backend.clear_session()

# ================== ResNet50 ==================
resnet_model = ResNet50(weights='imagenet', include_top=False, pooling='avg')
batch_size_resnet = 32

def extract_resnet(x):
    embs = []
    for i in range(0, len(x), batch_size_resnet):
        batch = x[i:i+batch_size_resnet]
        batch = tf.image.resize(batch, (224, 224))
        batch = preprocess_input(batch)
        emb = resnet_model(batch)
        embs.append(emb.numpy())
    return np.vstack(embs)

emb_train_resnet = extract_resnet(x_tr_f)
emb_test_resnet = extract_resnet(x_te_f)

# ---- KNN ResNet ----
knn = KNeighborsClassifier(n_neighbors=3,metric='euclidean')
knn.fit(emb_train_resnet, y_tr_f.ravel())
resnet_y_pred = knn.predict(emb_test_resnet)
resnet_acc = accuracy_score(y_te_f, resnet_y_pred)
resnet_f1 = f1_score(y_te_f, resnet_y_pred, average='macro')
resnet_cm = confusion_matrix(y_te_f, resnet_y_pred)

# ---- PCA ResNet ----
RES_Emb = np.vstack([emb_train_resnet, emb_test_resnet])
y_all = np.concatenate([y_tr_f, y_te_f]).ravel()

pca = PCA(n_components=2)
x_vis_pca = pca.fit_transform(RES_Emb)

plt.figure()
plt.scatter(x_vis_pca[:,0], x_vis_pca[:,1], c=y_all, cmap='viridis', s=10)
plt.colorbar()
plt.title("PCA 2D ResNet")
plt.savefig("pca_resnet.png")
plt.close()

# ---- TSNE ResNet ----
tsne = TSNE(n_components=2, random_state=42)
x_vis_tsne = tsne.fit_transform(RES_Emb)

plt.figure()
plt.scatter(x_vis_tsne[:,0], x_vis_tsne[:,1], c=y_all, cmap='viridis', s=10)
plt.colorbar()
plt.title("TSNE 2D ResNet")
plt.savefig("tsne_resnet.png")
plt.close()

# ---- Confusion Matrix ResNet ----
plt.figure(figsize=(6,5))
sns.heatmap(resnet_cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('ResNet Confusion Matrix')
plt.savefig('conf_resnet.png')
plt.close()

# ================== CLIP ==================
clip_model, clip_preprocess = clip.load("ViT-B/32", device=device)
clip_model.eval()
batch_size_clip = 16

def extract_clip(x):
    embs = []
    for i in range(0, len(x), batch_size_clip):
        batch = x[i:i+batch_size_clip]
        pil_imgs = [Image.fromarray(img.astype(np.uint8)) for img in batch]
        inputs = torch.stack([clip_preprocess(img) for img in pil_imgs]).to(device)
        with torch.no_grad():
            emb = clip_model.encode_image(inputs)
            emb /= emb.norm(dim=-1, keepdim=True)
            embs.append(emb.cpu())
    return torch.cat(embs, dim=0).numpy()

emb_train_clip = extract_clip(x_tr_f)
emb_test_clip = extract_clip(x_te_f)

# ---- KNN CLIP ----
knn.fit(emb_train_clip, y_tr_f.ravel())
clip_y_pred = knn.predict(emb_test_clip)
clip_acc = accuracy_score(y_te_f, clip_y_pred)
clip_f1 = f1_score(y_te_f, clip_y_pred, average='macro')
clip_cm = confusion_matrix(y_te_f, clip_y_pred)

# ---- PCA CLIP ----
CLIP_Emb = np.vstack([emb_train_clip, emb_test_clip])

pca = PCA(n_components=2)
x_vis_pca_clip = pca.fit_transform(CLIP_Emb)

plt.figure()
plt.scatter(x_vis_pca_clip[:,0], x_vis_pca_clip[:,1], c=y_all, cmap='viridis', s=10)
plt.colorbar()
plt.title("PCA 2D CLIP")
plt.savefig("pca_clip.png")
plt.close()

# ---- TSNE CLIP ----
tsne = TSNE(n_components=2, random_state=42)
x_vis_tsne_clip = tsne.fit_transform(CLIP_Emb)

plt.figure()
plt.scatter(x_vis_tsne_clip[:,0], x_vis_tsne_clip[:,1], c=y_all, cmap='viridis', s=10)
plt.colorbar()
plt.title("TSNE 2D CLIP")
plt.savefig("tsne_clip.png")
plt.close()

# ---- Confusion Matrix CLIP ----
plt.figure(figsize=(6,5))
sns.heatmap(clip_cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('CLIP Confusion Matrix')
plt.savefig('conf_clip.png')
plt.close()

# ================== AUTOENCODER =====================================
#==========================================================================
x_tr_norm = x_tr_f / 255.0
x_te_norm = x_te_f / 255.0

EMB_DIM = 150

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

autoencoder.fit(x_tr_norm, x_tr_norm,epochs=30,batch_size=64,shuffle=True,validation_data=(x_te_norm, x_te_norm))

encoder = models.Model(input_img, latent_norm)

ae_emb_train = encoder.predict(x_tr_norm)
ae_emb_test = encoder.predict(x_te_norm)

# ---- KNN Autoencoder ----
knn.fit(ae_emb_train, y_tr_f.ravel())
ae_y_pred = knn.predict(ae_emb_test)

ae_acc = accuracy_score(y_te_f, ae_y_pred)
ae_f1 = f1_score(y_te_f, ae_y_pred, average='macro')
ae_cm = confusion_matrix(y_te_f, ae_y_pred)

# ---- PCA AE ----
AE_Emb = np.vstack([ae_emb_train, ae_emb_test])

pca = PCA(n_components=2)
x_vis_pca_ae = pca.fit_transform(AE_Emb)

plt.figure()
plt.scatter(x_vis_pca_ae[:,0], x_vis_pca_ae[:,1], c=y_all, cmap='viridis', s=10)
plt.colorbar()
plt.title("PCA 2D Autoencoder")
plt.savefig("pca_autoencoder.png")
plt.close()

# ---- TSNE AE ----
tsne = TSNE(n_components=2, random_state=42)
x_vis_tsne_ae = tsne.fit_transform(AE_Emb)

plt.figure()
plt.scatter(x_vis_tsne_ae[:,0], x_vis_tsne_ae[:,1], c=y_all, cmap='viridis', s=10)
plt.colorbar()
plt.title("TSNE 2D Autoencoder")
plt.savefig("tsne_autoencoder.png")
plt.close()

# ---- Confusion Matrix AE ----
plt.figure(figsize=(6,5))
sns.heatmap(ae_cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Autoencoder Confusion Matrix')
plt.savefig('conf_autoencoder.png')
plt.close()

# ================== PARAMS ==================
resnet_params = resnet_model.count_params()
clip_params = sum(p.numel() for p in clip_model.parameters())

print("ResNet50 params:", resnet_params)
print("CLIP params:", clip_params)
print(f'Number of encoder parameters: {encoder.count_params()}')
# ==================  ==================
print("ResNet:", {"acc": resnet_acc, "f1": resnet_f1})
print("CLIP:", {"acc": clip_acc, "f1": clip_f1})
print("Autoencoder:", {"acc": ae_acc, "f1": ae_f1})

end = time.time()
print("Time (min):", round((end-start)/60, 2))


