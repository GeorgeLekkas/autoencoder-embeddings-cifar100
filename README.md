# Autoencoders & kNN στο CIFAR-100

🇬🇧 [English version](README.md)

Εργασία για το μάθημα **Βαθιά Μάθηση**: πώς επηρεάζουν τα embeddings ενός autoencoder την απόδοση ενός απλού ταξινομητή.

## Ιδέα

Ο ταξινομητής μένει **σταθερός**: kNN με k=3 και ευκλείδεια απόσταση. Αλλάζει μόνο η αναπαράσταση των εικόνων που του δίνουμε:

1. σκέτα pixels (baseline)
2. embeddings από Convolutional autoencoder
3. embeddings από προεκπαιδευμένα μοντέλα (ResNet50, CLIP)
4. embeddings από Fully-connected autoencoders

Σε κάθε πείραμα επιλέγονται τυχαία **10 κλάσεις** του CIFAR-100, με 500 εικόνες εκπαίδευσης και 100 εικόνες δοκιμής ανά κλάση.

## Αρχεία

| Αρχείο | Περιεχόμενο |
|---|---|
| `src/ASK_01.py` | Baseline: kNN στα pixels (10 επαναλήψεις) |
| `src/ASK_02.py` | CNN autoencoder + kNN (5 επαναλήψεις) |
| `src/ASK_03.py` | ResNet50 & CLIP & CNN autoencoder στα ίδια δεδομένα |
| `src/ASK_04.py` | Σύγκριση CNN και Fully-connected autoencoders (dim 150/300, με/χωρίς L2) |
| `report/ergasia.pdf` | Πλήρης αναφορά |

## Αποτελέσματα

**Baseline και CNN autoencoder** (μέσος όρος accuracy)

| Μέθοδος | Accuracy |
|---|---|
| kNN στα pixels | ~40% |
| kNN σε embeddings CNN autoencoder (dim=150, L2) | ~50% |

**Προεκπαιδευμένα μοντέλα** (ίδιο σύνολο δεδομένων)

| Μοντέλο | Accuracy | F1 | Διάσταση embedding |
|---|---|---|---|
| CLIP (ViT-B/32) | 0.92 | 0.91 | 512 |
| ResNet50 (ImageNet) | 0.89 | 0.89 | 2048 |
| CNN autoencoder | 0.54 | 0.54 | 150 |

**CNN και Fully-connected autoencoders** (accuracy, `_n` = με L2 κανονικοποίηση)

| Encoder | dim=150 | dim=300 |
|---|---|
| cnn_n | **0.54** | **0.51** |
| cnn | 0.45 | 0.40 |
| fc1_n | 0.48 | 0.47 |
| fc1 | 0.48 | 0.47 |
| fc2_n | 0.41 | 0.43 |
| fc2 | 0.41 | 0.42 |

> Οι δύο στήλες προέρχονται από διαφορετικές τυχαίες επιλογές κλάσεων, γι' αυτό συγκρίνουμε μόνο μέσα στην ίδια στήλη.

## Συμπεράσματα

- Ο **CNN autoencoder βελτιώνει τον kNN** από ~40% σε ~50% accuracy.
- Τα **προεκπαιδευμένα μοντέλα** (CLIP, ResNet) είναι πολύ καλύτερα (~90%). Έχουν εκπαιδευτεί σε πολύ περισσότερα δεδομένα και έχουν πολύ περισσότερες παραμέτρους. Οι κλάσεις που μπερδεύουν είναι σχεδόν οι ίδιες και στα δύο μοντέλα.
- Η **L2 κανονικοποίηση** του embedding ανεβάζει σημαντικά την απόδοση του CNN encoder (~+10%). Με μοναδιαία διανύσματα ισχύει ‖x − y‖ = √(2 − 2cos θ), οπότε ο kNN συγκρίνει μόνο κατευθύνσεις.
- Η **convolutional αρχιτεκτονική** δίνει καλύτερη αναπαράσταση από τις fully-connected, τόσο για ταξινόμηση όσο και οπτικά στην ανακατασκευή των εικόνων.

## Εγκατάσταση & εκτέλεση

```bash
pip install -r requirements.txt
cd src
python ASK_01.py
```

Τα γραφήματα (confusion matrices, PCA, t-SNE, ανακατασκευές) και τα CSV αποθηκεύονται στον φάκελο όπου τρέχει το script. Το CIFAR-100 κατεβαίνει αυτόματα μέσω Keras την πρώτη φορά.

Το `ASK_03.py` εκτελέστηκε σε Docker με το image `huggingface/transformers-pytorch-cpu`.

## Συγγραφέας

Γεώργιος Αλέξανδρος Λέκκας
