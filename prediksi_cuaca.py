import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, ConfusionMatrixDisplay

#Load Dataset 
df = pd.read_csv("weatherAUS.csv")

print("=== Data Awal ===")
print(df.head())
print("\nJumlah data:", len(df))

# Seleksi Fitur yang Relevan 

fitur = ["MinTemp", "MaxTemp", "Humidity3pm", "Pressure9am", "Pressure3pm", "Temp3pm", "RainToday"]
target = "RainTomorrow"

data = df[fitur + [target]].dropna()

# Ubah label kategorikal jadi numerik
data["RainToday"] = data["RainToday"].map({"No": 0, "Yes": 1})
data["RainTomorrow"] = data["RainTomorrow"].map({"No": 0, "Yes": 1})

# Pisahkan fitur (X) dan label (y) 
X = data.drop("RainTomorrow", axis=1)
y = data["RainTomorrow"]

# Bagi data menjadi latih dan uji
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# Normalisasi fitur numerik 
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Latih Model KNN 
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_scaled, y_train)

#7. Prediksi Data Uji 
y_pred = knn.predict(X_test_scaled)

# Evaluasi Model 
print("\n=== Evaluasi Model KNN ===")
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nLaporan Klasifikasi:")
print(classification_report(y_test, y_pred))
print("Akurasi Model:", round(accuracy_score(y_test, y_pred)*100, 2), "%")

# Visualisasi Confusion Matrix 
ConfusionMatrixDisplay.from_estimator(knn, X_test_scaled, y_test, cmap="Blues")
plt.title("Confusion Matrix - Prediksi Hujan Besok (KNN)")
plt.show()

# Visualisasi Korelasi Antar Fitur
plt.figure(figsize=(8,5))
sns.heatmap(data.corr(), annot=True, cmap="YlGnBu", fmt=".2f")
plt.title("Korelasi Antar Fitur Cuaca")
plt.show()

# Contoh Prediksi Data Baru 
contoh = [[18.3, 27.5, 65, 1012.3, 1009.6, 25.1, 0]]
contoh_scaled = scaler.transform(contoh)
prediksi = knn.predict(contoh_scaled)

hasil = "Akan Hujan" if prediksi[0] == 1 else "Tidak Akan Hujan"
print("\nPrediksi untuk data", contoh, "adalah:", hasil)
