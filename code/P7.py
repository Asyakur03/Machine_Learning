import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import warnings
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import f1_score, classification_report, confusion_matrix, roc_auc_score, roc_curve

# Mengabaikan warning yang tidak krusial
warnings.filterwarnings('ignore')
print("--- [P7] Library untuk Model SVC berhasil di-load ---")
print("\n" + "="*50)
print("--- Memulai Pertemuan 7: Model Alternatif (SVC) ---")
print("="*50)

# Langkah 1: Muat Data (Hasil dari P4)
try:
    train_df = pd.read_csv("train_set.csv")
    test_df = pd.read_csv("test_set.csv")
    print("Data 'train_set.csv' dan 'test_set.csv' berhasil dimuat.")
except FileNotFoundError:
    print("ERROR: File 'train_set.csv' atau 'test_set.csv' tidak ditemukan.")
    print("Pastikan Anda sudah menjalankan skrip 'pertemuan_4_data_prep.py' terlebih dahulu.")
    exit()

# Langkah 2: Pisahkan Fitur (X) dan Target (y)
TARGET = 'Lulus'
X_train = train_df.drop(TARGET, axis=1)
y_train = train_df[TARGET]
X_test = test_df.drop(TARGET, axis=1)
y_test = test_df[TARGET]

print(f"Data training dimuat: {X_train.shape}")
print(f"Data test dimuat: {X_test.shape}")

# Langkah 3: Definisikan Preprocessor (Sama seperti P5 & P6)
num_cols = X_train.select_dtypes(include=np.number).columns
preprocessor = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("sc", StandardScaler())]), num_cols),
], remainder="drop")

# Langkah 4: Buat Pipeline untuk SVM
print("\nMembangun pipeline untuk Support Vector Classifier (SVC)...")
pipe_svc = Pipeline([
    ("pre", preprocessor),
    # probability=True diperlukan untuk ROC-AUC, class_weight untuk data imbalance
    ("clf", SVC(probability=True, class_weight='balanced', random_state=42)) 
])

# Langkah 5: Tuning Ringkas untuk SVM
print("Memulai GridSearch untuk SVC...")
param_svc = {
    'clf__C': [0.1, 1, 10], # Parameter regularisasi
    'clf__kernel': ['linear', 'rbf'] # Jenis kernel
}
# n_splits=3 untuk tuning lebih cepat, P5/P6 bisa pakai 5
skf_svc = StratifiedKFold(n_splits=3, shuffle=True, random_state=42) 

gs_svc = GridSearchCV(pipe_svc, param_grid=param_svc, cv=skf_svc,
                      scoring="f1_macro", n_jobs=-1, verbose=1)

# Latih GridSearch pada data training
gs_svc.fit(X_train, y_train) 

best_svc = gs_svc.best_estimator_
print(f"\nBest params (GridSearch SVC): {gs_svc.best_params_}")
print(f"Best CV F1 (GridSearch SVC): {gs_svc.best_score_:.4f}")

# Langkah 6: Evaluasi Akhir SVC di Test Set
print("\n--- Evaluasi Akhir: Test Set (SVC Model) ---")
y_test_pred_svc = best_svc.predict(X_test)
y_test_proba_svc = best_svc.predict_proba(X_test)[:, 1]
auc_svc = roc_auc_score(y_test, y_test_proba_svc)

print(f"F1 Macro (test, SVC): {f1_score(y_test, y_test_pred_svc, average='macro'):.4f}")
print(f"ROC-AUC (test, SVC): {auc_svc:.4f}")
print("Classification Report (test, SVC):")
print(classification_report(y_test, y_test_pred_svc, digits=3))
print("Confusion Matrix (test, SVC):")
print(confusion_matrix(y_test, y_test_pred_svc))

# Langkah 7: Visualisasi ROC untuk SVC
print("Membuat plot 'p7_roc_svc.png'...")
fpr_svc, tpr_svc, _ = roc_curve(y_test, y_test_proba_svc)
plt.figure()
plt.plot(fpr_svc, tpr_svc, label=f"SVC ROC Curve (AUC = {auc_svc:.3f})", color='green')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
plt.title("ROC Curve SVC (Test Set)"); plt.legend()
plt.tight_layout(); plt.savefig("p7_roc_svc.png", dpi=120)
plt.close()

# Langkah 8: Simpan model SVC
print("\nMenyimpan model SVC...")
joblib.dump(best_svc, "final_svc_model.pkl")
print("Model 'final_svc_model.pkl' disimpan.")

print("\n" + "="*50)
print("--- SEMUA PROSES SELESAI (P4, P5, P6, P7) ---")
print("="*50)