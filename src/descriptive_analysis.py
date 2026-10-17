# ==============================
# DESCRIPTIVE ANALYSIS
# ==============================

import matplotlib
matplotlib.use('Agg')  # Use non-blocking backend for server environment
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from scipy import stats
import os
import json
import base64
from io import BytesIO


BIOMARKERS_INFO = {
    "ATP_umol_L": {"name": "ATP", "unit": "µmol/L", "description": "Adénosine triphosphate - taux d'énergie cellulaire"},
    "Cortisol_ng_mL": {"name": "Cortisol", "unit": "ng/mL", "description": "Hormone du stress principal"},
    "IL6_pg_mL": {"name": "Interleukine 6", "unit": "pg/mL", "description": "Marqueur d'inflammation"},
    "TNF_alpha_pg_mL": {"name": "TNF-α", "unit": "pg/mL", "description": "Facteur de nécrose tumorale"},
    "Glucose_mg_dL": {"name": "Glucose", "unit": "mg/dL", "description": "Niveau de glucose sanguin"},
    "Cortisol_AM_ng_mL": {"name": "Cortisol AM", "unit": "ng/mL", "description": "Cortisol du matin"},
    "DHEA_ng_mL": {"name": "DHEA", "unit": "ng/mL", "description": "Déhydroépiandrostérone"}
}


def basic_statistics(df):
    """Statistiques descriptives globales"""
    print("\nStatistiques descriptives :")
    print(df.describe())


def stress_distribution(df):
    """Distribution des niveaux de stress"""
    print("\nDistribution du stress :")
    print(df["Stress_Class"].value_counts())


def mean_by_stress(df):
    """Moyennes des biomarqueurs par niveau de stress"""
    print("\nMoyennes par niveau de stress :")
    print(df.groupby("Stress_Class").mean(numeric_only=True))


def correlation_matrix(df):
    """Affichage de la matrice de corrélation"""
    plt.figure(figsize=(10, 8))
    numeric_df = df.select_dtypes(include=["number"]) 
    sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm")
    plt.title("Matrice de corrélation")
    plt.show()


def feature_importance(X, y):
    """Importance des biomarqueurs"""
    model = RandomForestClassifier(random_state=42)
    model.fit(X, y)

    importances = pd.Series(model.feature_importances_, index=X.columns)
    importances.sort_values().plot(kind="barh")
    plt.title("Importance des biomarqueurs")
    plt.show()


# ==============================
# NOUVELLES FONCTIONS
# ==============================

def get_biomarkers_table():
    """Retourne le tableau scientifique des biomarqueurs"""
    data = []
    for col, info in BIOMARKERS_INFO.items():
        data.append({
            "Biomarqueur": info['name'],
            "Colonne": col,
            "Unité": info['unit'],
            "Description": info['description']
        })
    html = pd.DataFrame(data).to_html(classes='table table-striped table-sm', index=False)
    return html


def get_data_preview(df, max_rows=5):
    """Retourne un aperçu des données et types de colonnes"""
    preview_html = f"<h5>Aperçu des données ({len(df)} lignes, {len(df.columns)} colonnes)</h5>"
    preview_html += df.head(max_rows).to_html(classes='table table-striped table-sm', index=False)
    
    preview_html += "<h5 class='mt-3'>Types de colonnes</h5>"
    dtypes_df = pd.DataFrame({
        "Colonne": df.columns,
        "Type": df.dtypes.values
    })
    preview_html += dtypes_df.to_html(classes='table table-striped table-sm', index=False)
    
    return preview_html


def get_advanced_statistics(df):
    """Statistiques descriptives avancées"""
    numeric_df = df.select_dtypes(include=['number'])
    
    # Calculer skewness et kurtosis colonne par colonne
    skewness_values = [stats.skew(numeric_df[col].dropna()) for col in numeric_df.columns]
    kurtosis_values = [stats.kurtosis(numeric_df[col].dropna()) for col in numeric_df.columns]
    
    stats_df = pd.DataFrame({
        'Biomarqueur': numeric_df.columns,
        'Moyenne': numeric_df.mean().values,
        'Std': numeric_df.std().values,
        'Min': numeric_df.min().values,
        'Q1': numeric_df.quantile(0.25).values,
        'Médiane': numeric_df.median().values,
        'Q3': numeric_df.quantile(0.75).values,
        'Max': numeric_df.max().values,
        'Skewness': skewness_values,
        'Kurtosis': kurtosis_values
    })
    
    html = stats_df.round(4).to_html(classes='table table-striped table-sm', index=False)
    return html


def plot_histogram_biomarker(df, biomarker, output_path='static'):
    """Histogramme: count vs biomarqueur"""
    os.makedirs(output_path, exist_ok=True)
    
    plt.figure(figsize=(8, 5))
    plt.hist(df[biomarker].dropna(), bins=20, color='steelblue', edgecolor='black', alpha=0.7)
    plt.xlabel(f"{biomarker} ({BIOMARKERS_INFO.get(biomarker, {}).get('unit', '')})")
    plt.ylabel("Nombre d'observations")
    plt.title(f"Distribution - {BIOMARKERS_INFO.get(biomarker, {}).get('name', biomarker)}")
    plt.tight_layout()
    
    img_path = os.path.join(output_path, f'histogram_{biomarker}.png')
    plt.savefig(img_path, dpi=100, bbox_inches='tight')
    plt.close()
    return img_path


def plot_biomarker_vs_stress(df, biomarker, output_path='static'):
    """Courbe: biomarqueur vs classe de stress"""
    os.makedirs(output_path, exist_ok=True)
    
    plt.figure(figsize=(8, 5))
    for stress in df['Stress_Class'].unique():
        data = df[df['Stress_Class'] == stress][biomarker]
        plt.scatter([stress]*len(data), data, alpha=0.6, label=stress, s=50)
    
    plt.xlabel("Classe de stress")
    plt.ylabel(f"{biomarker} ({BIOMARKERS_INFO.get(biomarker, {}).get('unit', '')})")
    plt.title(f"{BIOMARKERS_INFO.get(biomarker, {}).get('name', biomarker)} par classe de stress")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    img_path = os.path.join(output_path, f'stress_vs_{biomarker}.png')
    plt.savefig(img_path, dpi=100, bbox_inches='tight')
    plt.close()
    return img_path


def plot_density_curves(df, biomarker, output_path='static'):
    """Courbes de densité par classe de stress"""
    os.makedirs(output_path, exist_ok=True)
    
    plt.figure(figsize=(8, 5))
    for stress in sorted(df['Stress_Class'].unique()):
        data = df[df['Stress_Class'] == stress][biomarker].dropna()
        data.plot.density(label=stress, linewidth=2)
    
    plt.xlabel(f"{biomarker} ({BIOMARKERS_INFO.get(biomarker, {}).get('unit', '')})")
    plt.ylabel("Densité")
    plt.title(f"Distribution de densité - {BIOMARKERS_INFO.get(biomarker, {}).get('name', biomarker)}")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    img_path = os.path.join(output_path, f'density_{biomarker}.png')
    plt.savefig(img_path, dpi=100, bbox_inches='tight')
    plt.close()
    return img_path


def plot_feature_importance_chart(model, X, output_path='static'):
    """Graphique d'importance des features"""
    os.makedirs(output_path, exist_ok=True)
    
    importances = pd.Series(model.feature_importances_, index=X.columns).sort_values()
    
    plt.figure(figsize=(8, 6))
    importances.plot(kind='barh', color='steelblue')
    plt.xlabel("Importance")
    plt.title("Importance des biomarqueurs (Random Forest)")
    plt.tight_layout()
    
    img_path = os.path.join(output_path, 'feature_importance.png')
    plt.savefig(img_path, dpi=100, bbox_inches='tight')
    plt.close()
    return img_path


def compute_anova_by_class(df, X_columns=None):
    """Test ANOVA par classe de stress pour tous les biomarqueurs"""
    if X_columns is None:
        X_columns = df.select_dtypes(include=['number']).columns.tolist()
        if 'Stress_Class' in X_columns:
            X_columns.remove('Stress_Class')
    
    results = []
    stress_classes = sorted(df['Stress_Class'].unique())
    
    for biomarker in X_columns:
        groups = [df[df['Stress_Class'] == stress][biomarker].dropna().values 
                  for stress in stress_classes]
        
        # ANOVA F-test
        f_stat, p_value = stats.f_oneway(*groups)
        
        results.append({
            'Biomarqueur': biomarker,
            'F_stat': f_stat,
            'p_value': p_value,
            'Significatif': 'Oui' if p_value < 0.05 else 'Non'
        })
    
    anova_df = pd.DataFrame(results).sort_values('p_value')
    return anova_df
