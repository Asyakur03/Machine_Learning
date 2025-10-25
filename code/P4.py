import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import warnings
from io import StringIO
from sklearn.model_selection import train_test_split

# Mengabaikan warning yang tidak krusial
warnings.filterwarnings('ignore')
print("--- [P4] Library untuk Persiapan Data berhasil di-load ---")

def create_dataset():
    """
    Membuat dataset yang lebih besar untuk menghindari error split/CV.
    Menggunakan 10 data asli + 40 data sintetis.
    """
    original_data = """IPK,Jumlah_Absensi,Waktu_Belajar_Jam,Lulus
3.8,3,10,1
2.5,8,5,0
3.4,4,7,1
2.1,12,2,0
3.9,2,12,1
2.8,6,4,0
3.2,5,8,1
2.7,7,3,0
3.6,4,9,1
2.3,9,4,0
"""
    df_original = pd.read_csv(StringIO(original_data))
    
    np.random.seed(42)
    ipk_lulus = np.random.uniform(3.0, 4.0, 20)
    absen_lulus = np.random.randint(0, 6, 20)
    waktu_lulus = np.random.randint(6, 16, 20)
    
    ipk_gagal = np.random.uniform(2.0, 3.2, 20)
    absen_gagal = np.random.randint(5, 16, 20)
    waktu_gagal = np.random.randint(0, 7, 20)

    data_sintetis = {
        'IPK': np.concatenate([ipk_lulus, ipk_gagal]),
        'Jumlah_Absensi': np.concatenate([absen_lulus, absen_gagal]),
        'Waktu_Belajar_Jam': np.concatenate([waktu_lulus, waktu_gagal]),
        'Lulus': np.concatenate([np.ones(20, dtype=int), np.zeros(20, dtype=int)])
    }
    df_sintetis = pd.DataFrame(data_sintetis)
    
    df = pd.concat([df_original, df_sintetis]).sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"Dataset berhasil dibuat dengan total {len(df)} baris.")
    return df

print("\n" + "="*50)
print("--- Memulai Pertemuan 4: Persiapan Data ---")
print("="*50)

# Langkah 1 & 2: Buat & Muat Data
df = create_dataset()
df.to_csv("kelulusan_mahasiswa.csv", index=False)
print("\nInfo Dataset:")
df.info()

# Langkah 3: Cleaning
df = df.drop_duplicates()
print(f"\nData setelah drop_duplicates: {df.shape}")

print("Membuat plot 'p4_boxplot_ipk.png'...")
sns.boxplot(x=df['IPK'])
plt.title("Boxplot IPK")
plt.savefig("p4_boxplot_ipk.png", dpi=120)
plt.close()

# Langkah 4: Exploratory Data Analysis (EDA)
print("\nStatistik Deskriptif (Langkah 4):")
print(df.describe())

print("Membuat plot EDA (hist, scatter, heatmap)...")
# Histplot
sns.histplot(df['IPK'], bins=10, kde=True)
plt.title("Distribusi IPK")
plt.savefig("p4_hist_ipk.png", dpi=120)
plt.close()

# Scatterplot
sns.scatterplot(x='IPK', y='Waktu_Belajar_Jam', data=df, hue='Lulus')
plt.title("IPK vs Waktu Belajar")
plt.savefig("p4_scatter.png", dpi=120)
plt.close()

# Heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Heatmap Korelasi")
plt.savefig("p4_heatmap.png", dpi=120)
plt.close()
print("Semua plot EDA berhasil disimpan.")

# Langkah 5: Feature Engineering
df['Rasio_Absensi'] = df['Jumlah_Absensi'] / 14 # Asumsi 14 pertemuan
df['IPK_x_Study'] = df['IPK'] * df['Waktu_Belajar_Jam']
df.to_csv("processed_kelulusan.csv", index=False)
print("\nFeature Engineering selesai. Data disimpan ke 'processed_kelulusan.csv'")

# Langkah 6: Splitting Dataset
X = df.drop('Lulus', axis=1)
y = df['Lulus']

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)

print("\nDataset berhasil di-split (Langkah 6):")
print(f"Train set: {X_train.shape}, Validation set: {X_val.shape}, Test set: {X_test.shape}")

# --- [PERBAIKAN] Langkah 7: Simpan Data Split ke File ---
# Ini adalah langkah penting agar file P5, P6, dan P7 bisa berjalan
print("\nMenyimpan data split ke CSV untuk pertemuan selanjutnya...")
try:
    # Menggabungkan X dan y untuk memastikan integritas data saat disimpan
    train_df = pd.concat([X_train, y_train], axis=1)
    val_df = pd.concat([X_val, y_val], axis=1)
    test_df = pd.concat([X_test, y_test], axis=1)
    
    train_df.to_csv("train_set.csv", index=False)
    val_df.to_csv("val_set.csv", index=False)
    test_df.to_csv("test_set.csv", index=False)
    
    print("Berhasil menyimpan: 'train_set.csv', 'val_set.csv', 'test_set.csv'")
except Exception as e:
    print(f"Gagal menyimpan data split: {e}")

print("\n" + "="*50)
print("--- PROSES PERTEMUAN 4 SELESAI ---")
print("="*50)