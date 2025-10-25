import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import joblib
import warnings
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from lightgbm import LGBMClassifier
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import f1_score, classification_report, confusion_matrix, roc_auc_score, roc_curve

# Mengabaikan warning yang tidak krusial
warnings.filterwarnings('ignore')
print("--- [P6] Library untuk Tuning LGBM berhasil di-load ---")
print("\n" + "="*50)
print("--- Memulai Pertemuan 6: Tuning & Evaluasi LGBM ---")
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

# Langkah 3: Definisikan Preprocessor (Sama seperti P5)
num_cols = X_train.select_dtypes(include=np.number).columns
preprocessor = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("sc", StandardScaler())]), num_cols),
], remainder="drop")

# Langkah 4: Definisikan Pipeline LGBM untuk Tuning
pipe_lgbm = Pipeline([
    ("pre", preprocessor),
    ("clf", LGBMClassifier(class_weight='balanced', random_state=42, verbose=-1))
])

# Langkah 5: Validasi Silang & Tuning LGBM
print("\n--- Tuning: GridSearch LightGBM ---")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Parameter grid untuk LGBM
param_lgbm = {
    "clf__n_estimators": [100, 300], # Mengurangi jumlah untuk tuning lebih cepat
    "clf__max_depth": [-1, 10, 20],
    "clf__learning_rate": [0.01, 0.05, 0.1],
    "clf__num_leaves": [20, 31] # Mengurangi jumlah
}
gs_lgbm = GridSearchCV(pipe_lgbm, param_grid=param_lgbm, cv=skf,
                       scoring="f1_macro", n_jobs=-1, verbose=1)

# Latih GridSearch pada data training
gs_lgbm.fit(X_train, y_train)

print(f"\nBest params (GridSearch LGBM): {gs_lgbm.best_params_}")
print(f"Best CV F1 (GridSearch LGBM): {gs_lgbm.best_score_:.4f}")

# Dapatkan model terbaik dari GridSearch
final_model_lgbm = gs_lgbm.best_estimator_

# Langkah 6: Evaluasi Akhir di Test Set
print("\n--- Evaluasi Akhir: Test Set (LGBM Model) ---")
y_test_pred_lgbm = final_model_lgbm.predict(X_test)

print(f"F1 Macro (test, LGBM): {f1_score(y_test, y_test_pred_lgbm, average='macro'):.4f}")
print("Classification Report (test, LGBM):")
print(classification_report(y_test, y_test_pred_lgbm, digits=3))
print("Confusion Matrix (test, LGBM):")
print(confusion_matrix(y_test, y_test_pred_lgbm))

# Langkah 7: Plot ROC (Evaluasi)
print("\nMembuat plot ROC...")
try:
    y_test_proba_lgbm = final_model_lgbm.predict_proba(X_test)[:, 1]
    auc_lgbm = roc_auc_score(y_test, y_test_proba_lgbm)
    print(f"ROC-AUC (test, LGBM): {auc_lgbm:.4f}")

    fpr, tpr, _ = roc_curve(y_test, y_test_proba_lgbm)
    plt.figure()
    plt.plot(fpr, tpr, label=f"LGBM ROC Curve (AUC = {auc_lgbm:.3f})")
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC Curve LGBM (Test Set)"); plt.legend()
    plt.tight_layout(); plt.savefig("p6_roc_lgbm.png", dpi=120)
    plt.close()
    print("Plot 'p6_roc_lgbm.png' disimpan.")
except Exception as e:
    print(f"Gagal membuat plot ROC: {e}")

# Langkah 8: Pentingnya Fitur
print("\n--- Feature Importance (LGBM) ---")
try:
    importances = final_model_lgbm.named_steps["clf"].feature_importances_
    fn = final_model_lgbm.named_steps["pre"].get_feature_names_out()
    fn_cleaned = [name.split('__')[-1] for name in fn]
    
    top = sorted(zip(fn_cleaned, importances), key=lambda x: x[1], reverse=True)
    print("Top feature importance (LGBM):")
    for name, val in top:
        print(f"{name}: {val:.4f}")
except Exception as e:
    print(f"Feature importance tidak tersedia: {e}")

# Langkah 9: Simpan Model
print("\nMenyimpan model LGBM...")
joblib.dump(final_model_lgbm, "final_lgbm_model.pkl")
print("Model disimpan sebagai 'final_lgbm_model.pkl'")

print("\n" + "="*50)
print("--- PROSES PERTEMUAN 6 SELESAI ---")
print("="*50)