# ==============================
# MAIN FILE - TEST MODEL
# ==============================

from src.preprocessing import *
from src.descriptive_analysis import *
from src.modeling import *
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# ------------------------------
# 1. Chargement et préparation
# ------------------------------
df = load_data("Data/Anxiety BC Dataset.xlsx")

df = clean_data(df)

# On encode les labels numériques pour le modèle
df = encode_target(df)  # 1=Moderate, 2=High, 0=Low si présent

# Mapping pour afficher les mots
label_mapping = {0: "Low_Stress", 1: "Moderate_Stress", 2: "High_Stress"}

# ------------------------------
# 2. Analyse descriptive
# ------------------------------
basic_statistics(df)
stress_distribution(df)
# mean_by_stress(df)  # Optionnel si certaines colonnes sont non numériques
correlation_matrix(df)

X, y = split_features_target(df)
feature_importance(X, y)

# ------------------------------
# 3. Analyse prédictive
# ------------------------------
X_train, X_test, y_train, y_test = split_data(X, y)

# LazyPredict (avec données non normalisées pour RF)
run_lazypredict(X_train, X_test, y_train, y_test)

# Optimisation RandomForest
best_model = optimize_random_forest(X_train, y_train)

# ------------------------------
# 4. Evaluation finale
# ------------------------------
y_pred = best_model.predict(X_test)

# Affichage clair des prédictions
print("\n=== Aperçu des prédictions sur X_test ===")
for réel, prédit in zip(y_test[:10], y_pred[:10]):  # les 10 premières lignes
    print(f"Réel: {label_mapping[réel]} → Prédit: {label_mapping[prédit]}")

# Matrice de confusion
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d",
            xticklabels=[label_mapping[i] for i in sorted(label_mapping)],
            yticklabels=[label_mapping[i] for i in sorted(label_mapping)],
            cmap="Blues")
plt.xlabel("Prédit")
plt.ylabel("Réel")
plt.title("Matrice de confusion")
plt.show()

# Classification report
print("\n=== Rapport de classification ===")
print(classification_report(y_test, y_pred, target_names=[label_mapping[i] for i in sorted(label_mapping)]))
