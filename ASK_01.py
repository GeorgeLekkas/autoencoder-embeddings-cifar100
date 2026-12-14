import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.neighbors import KNeighborsClassifier
import time
from sklearn.metrics import f1_score, accuracy_score,confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

start=time.time()

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar100.load_data(label_mode='fine')

print("Σχήμα x_train:", x_train.shape)
print("Σχήμα y_train:", y_train.shape)
print("Σχήμα x_test:", x_test.shape)
print("Σχήμα y_test:", y_test.shape)

ACC=[]
F1=[]
for i in range(1,11):
    selected_classes = np.random.choice(np.arange(1, 101), size=10, replace=False)
    mask_train = np.isin(y_train, selected_classes)
    x_train_filtered = x_train[mask_train[:, 0]]
    y_train_filtered = y_train[mask_train[:, 0]]

    mask_test = np.isin(y_test, selected_classes)
    x_test_filtered = x_test[mask_test[:, 0]]
    y_test_filtered = y_test[mask_test[:, 0]]

    x_train_filtered = x_train_filtered.astype('float32')
    x_train_filtered = x_train_filtered / x_train_filtered.max()

    x_test_filtered = x_test_filtered.astype('float32')
    x_test_filtered = x_test_filtered / x_test_filtered.max()

    x_tr_f = x_train_filtered.reshape(x_train_filtered.shape[0], -1)
    x_te_f = x_test_filtered.reshape(x_test_filtered.shape[0], -1)

    y_tr_f = y_train_filtered[:, 0]
    y_te_f = y_test_filtered[:, 0]


    knn = KNeighborsClassifier(n_neighbors=3,metric='euclidean')
    knn.fit(x_tr_f, y_tr_f)
    y_pred = knn.predict(x_te_f)
    accuracy = knn.score(x_te_f, y_te_f)
    f1score =  f1_score(y_te_f, y_pred, average='macro')
    AC=round(accuracy,2)
    ACC.append(accuracy)
    f1= f1_score(y_te_f, y_pred, average='macro')
    F1.append(round(f1,2))
    print(f"Ακρίβεια στο test set{i} : {AC}")
    print(f'f1-score στο test set{i} : {f1}"')
    print('')
    if i==5 or i==8:
        cm = confusion_matrix(y_te_f, y_pred)
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.title('Confusion Matrix')
        plt.savefig(f'baseline_confution{i}.png')
        plt.close()


meanacc=sum(ACC) / float(len(ACC))

print(f'  mean og accuracy is {meanacc} ' )
std_acc = np.std(ACC)
print("Std Dev Accuracy:", std_acc)
print('')
Stat=pd.DataFrame({'accuracy':ACC,'f1-score': F1})
Stat.to_csv('Stat.csv')

end=time.time()
print(f'it took {round((end-start)/60,2)} minutes')

