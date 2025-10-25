import pandas as pd
import numpy as np
import warnings
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score, classification_report

# Mengabaikan warning yang tidak krusial
warnings.filterwarnings('ignore')
print("--- [P5] Library untuk Baseline Model berhasil di-load ---")
print("\n" + "="*50)
print("--- Memulai Pertemuan 5: Baseline Modeling ---")
print("="*50)

# Langkah 1: Muat Data (Hasil dari P4)
try:
    train_df = pd.read_csv("train_set.csv")
    val_df = pd.read_csv("val_set.csv")
    print("Data 'train_set.csv' dan 'val_set.csv' berhasil dimuat.")
except FileNotFoundError:
    print("ERROR: File 'train_set.csv' atau 'val_set.csv' tidak ditemukan.")
    print("Pastikan Anda sudah menjalankan skrip 'pertemuan_4_data_prep.py' terlebih dahulu.")
    exit()

# Langkah 2: Pisahkan Fitur (X) dan Target (y)
TARGET = 'Lulus'
X_train = train_df.drop(TARGET, axis=1)
y_train = train_df[TARGET]
X_val = val_df.drop(TARGET, axis=1)
y_val = val_df[TARGET]

print(f"Data training dimuat: {X_train.shape}")
print(f"Data validasi dimuat: {X_val.shape}")

# Langkah 3: Definisikan Preprocessor
# Preprocessor ini akan digunakan secara konsisten di semua model
num_cols = X_train.select_dtypes(include=np.number).columns
preprocessor = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("sc", StandardScaler())]), num_cols),
], remainder="drop")

print("\nPreprocessor berhasil didefinisikan.")

# Langkah 4: Model 1 - Baseline Logistic Regression
print("\n--- Model 1: Baseline Logistic Regression ---")
pipe_lr = Pipeline([
    ("pre", preprocessor), 
    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))
])
# Latih model HANYA pada data training
pipe_lr.fit(X_train, y_train)

# Evaluasi model HANYA pada data validasi
y_val_pred_lr = pipe_lr.predict(X_val)
print(f"Baseline (LogReg) F1 Macro (val): {f1_score(y_val, y_val_pred_lr, average='macro'):.4f}")
print("Classification Report (LogReg Val):")
print(classification_report(y_val, y_val_pred_lr, digits=3))

# Langkah 5: Model 2 - Baseline LightGBM
print("\n--- Model 2: Baseline LightGBM (LGBM) ---")
pipe_lgbm = Pipeline([
    ("pre", preprocessor),
    # n_estimators=300 dan class_weight='balanced' sebagai baseline yang kuat
    ("clf", LGBMClassifier(n_estimators=300, class_weight='balanced', random_state=42, verbose=-1))
])
# Latih model HANYA pada data training
pipe_lgbm.fit(X_train, y_train)

# Evaluasi model HANYA pada data validasi
y_val_lgbm = pipe_lgbm.predict(X_val)
print(f"Baseline (LGBM) F1 Macro (val): {f1_score(y_val, y_val_lgbm, average='macro'):.4f}")
print("Classification Report (LGBM Val):")
print(classification_report(y_val, y_val_lgbm, digits=3))


print("\n" + "="*50)
print("--- PROSES PERTEMUAN 5 SELESAI ---")
print("="*50)