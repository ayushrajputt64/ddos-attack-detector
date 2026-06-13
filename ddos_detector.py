import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# ─── 1. LOAD & COMBINE 3 DATASETS ─────────────────────────────────────────────
print("Loading datasets... (this may take a minute)")

files = {
    'DrDoS_DNS': 'DrDoS_DNS.csv',
    'Syn':       'Syn.csv',
    'UDPLag':    'UDPLag.csv'
}

dfs = []
for attack_type, filename in files.items():
    print(f"  Loading {attack_type}...")
    df_temp = pd.read_csv(filename, low_memory=False)
    # Sample 50,000 rows from each to keep RAM manageable
    if len(df_temp) > 30000:
        df_temp = df_temp.sample(30000, random_state=42)
    dfs.append(df_temp)

df = pd.concat(dfs, ignore_index=True)
print(f"\nCombined dataset: {df.shape[0]} rows, {df.shape[1]} columns")

# ─── 2. FIND LABEL COLUMN ─────────────────────────────────────────────────────
# Print columns so we can find the label
label_col = None
for col in df.columns:
    if 'label' in col.lower():
        label_col = col
        break

print(f"Label column found: '{label_col}'")
print(f"\nClass distribution:\n{df[label_col].value_counts()}")

# ─── 3. CLEAN DATA ────────────────────────────────────────────────────────────
print("\nCleaning data...")

# Strip whitespace from column names
df.columns = df.columns.str.strip()
label_col = label_col.strip()

# Drop non-numeric columns except label
df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna()

# Separate label
y_raw = df[label_col].str.strip()
df = df.drop(label_col, axis=1)

# Keep only numeric columns
df = df.select_dtypes(include=[np.number])
print(f"Features after cleaning: {df.shape[1]}")

# ─── 4. ENCODE LABELS ─────────────────────────────────────────────────────────
# Simplify: BENIGN = 0, any attack = 1
y = y_raw.apply(lambda x: 0 if x.upper() == 'BENIGN' else 1)

# Balance classes to avoid biased model
from sklearn.utils import resample
df_combined = df.copy()
df_combined['label'] = y.values
benign = df_combined[df_combined['label'] == 0]
attacks = df_combined[df_combined['label'] == 1].sample(20000, random_state=42)

# Oversample benign to match
benign_oversampled = resample(benign, replace=True, n_samples=20000, random_state=42)
df_balanced = pd.concat([benign_oversampled, attacks])
df_balanced = df_balanced.sample(frac=1, random_state=42)
y = df_balanced['label']
df = df_balanced.drop('label', axis=1)
print(f"\nBalanced class distribution:\n{y.value_counts()}")
print(f"\nFinal class distribution:\n{y.value_counts()}")

# ─── 5. TRAIN/TEST SPLIT ──────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    df, y, test_size=0.2, random_state=42
)
print(f"\nTraining samples: {len(X_train)} | Test samples: {len(X_test)}")

# ─── 6. TRAIN RANDOM FOREST ───────────────────────────────────────────────────
print("\nTraining Random Forest... (30-60 seconds)")
model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)
print("Training complete!")

# ─── 7. EVALUATE ──────────────────────────────────────────────────────────────
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\nAccuracy: {acc * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Benign", "DDoS Attack"]))

# ─── 8. CONFUSION MATRIX ──────────────────────────────────────────────────────
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Reds",
            xticklabels=["Benign", "DDoS Attack"],
            yticklabels=["Benign", "DDoS Attack"])
plt.title("Confusion Matrix — DDoS Attack Detector")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.show()
print("Saved: confusion_matrix.png")

# ─── 9. FEATURE IMPORTANCE ────────────────────────────────────────────────────
importances = pd.Series(model.feature_importances_, index=df.columns)
top10 = importances.nlargest(10)

plt.figure(figsize=(8, 5))
top10.sort_values().plot(kind="barh", color="#C0392B")
plt.title("Top 10 Most Important Features for DDoS Detection")
plt.xlabel("Importance Score")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)
plt.show()
print("Saved: feature_importance.png")

# ─── 10. ATTACK TYPE BREAKDOWN ────────────────────────────────────────────────
print("\nGenerating attack type breakdown...")
attack_counts = y_raw[y_raw.str.upper() != 'BENIGN'].value_counts()

plt.figure(figsize=(8, 4))
attack_counts.plot(kind="bar", color=["#C0392B", "#E74C3C", "#EC7063"])
plt.title("DDoS Attack Type Distribution in Dataset")
plt.xlabel("Attack Type")
plt.ylabel("Number of Records")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig("attack_distribution.png", dpi=150)
plt.show()
print("Saved: attack_distribution.png")

print("\nDone! 3 charts saved to your folder.")