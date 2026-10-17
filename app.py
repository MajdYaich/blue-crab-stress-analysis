from flask import Flask, render_template, request, jsonify
import pandas as pd
import time
from src.preprocessing import *
from src.descriptive_analysis import (
    get_biomarkers_table, get_data_preview, get_advanced_statistics,
    plot_histogram_biomarker, plot_biomarker_vs_stress, plot_density_curves,
    plot_feature_importance_chart, compute_anova_by_class, BIOMARKERS_INFO
)
from src.modeling import *
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys
from sklearn.metrics import confusion_matrix, classification_report
import json
import traceback
import threading
from pathlib import Path
# Import VLM model (using LLaVA variant)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'code'))
from vlm_blue_crab_llava import BlueCrabVLM, STRESS_QUESTIONS

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['STATIC_FOLDER'] = 'static'
app.config['ENV'] = 'development'
app.config['JSON_SORT_KEYS'] = False
# Increase timeouts to allow model inference on CPU (can be 5+ minutes)
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 0
app.config['PROPAGATE_EXCEPTIONS'] = True
# This doesn't directly set request timeout but prevents premature connection closure
import signal
import threading
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['STATIC_FOLDER'], exist_ok=True)

# Global variables
model = None
X_test_global = None
y_test_global = None
X_train_global = None
df_global = None
X_global = None
y_global = None
processing_status = {"status": "ready", "message": ""}
label_mapping = {0: "Stress Faible", 1: "Stress Modéré", 2: "Stress Élevé"}
vlm_model = None  # VLM model will be lazily loaded on first use
vlm_model_loading = False
vlm_model_ready = False
vlm_model_error = None
vlm_model_init_start_time = None  # Track when initialization started

# ======================================
# 0. VLM MODEL INITIALIZATION
# ======================================

def initialize_vlm_model_background():
    """Load VLM model in background thread on startup"""
    global vlm_model, vlm_model_loading, vlm_model_ready, vlm_model_error, vlm_model_init_start_time
    
    try:
        vlm_model_loading = True
        vlm_model_init_start_time = time.time()
        print(f"[VLM] ============================================", flush=True)
        print(f"[VLM] Starting background model initialization...", flush=True)
        print(f"[VLM] This may take 1-2 minutes on first run.", flush=True)
        print(f"[VLM] Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
        print(f"[VLM] ============================================", flush=True)
        sys.stdout.flush()
        
        vlm_model = BlueCrabVLM(use_4bit=True)  # GPU-optimized with 4-bit quantization
        vlm_model_ready = True
        elapsed_time = time.time() - vlm_model_init_start_time
        print(f"[VLM] ============================================", flush=True)
        print(f"[VLM] ✅ Model initialized successfully!", flush=True)
        print(f"[VLM] Initialization time: {elapsed_time:.1f} seconds ({elapsed_time/60:.1f} minutes)", flush=True)
        print(f"[VLM] Model device: {vlm_model.device}", flush=True)
        print(f"[VLM] ============================================", flush=True)
        sys.stdout.flush()
        
    except Exception as e:
        vlm_model_error = str(e)
        print(f"[VLM] ============================================", flush=True)
        print(f"[VLM] ❌ ERROR - Failed to initialize model!", flush=True)
        print(f"[VLM] Error message: {str(e)}", flush=True)
        print(f"[VLM] ============================================", flush=True)
        traceback.print_exc()
        sys.stdout.flush()
    finally:
        vlm_model_loading = False

# ======================================
# 1. PAGE D'ACCUEIL & UPLOAD DE FICHIER
# ======================================

def process_file_background(filepath, filename):
    """Process file in background thread"""
    global model, X_test_global, y_test_global, df_global, X_global, y_global, X_train_global, processing_status
    
    try:
        processing_status = {"status": "processing", "message": "Lecture du fichier..."}
        print(f"[LOG] Processing file: {filename}", flush=True)
        
        # Load file
        df = pd.read_excel(filepath) if filename.endswith(('.xlsx', '.xls')) else pd.read_csv(filepath)
        print(f"[LOG] Data loaded: {df.shape}", flush=True)
        
        processing_status = {"status": "processing", "message": "Nettoyage des données..."}
        df = clean_data(df)
        print(f"[LOG] Data cleaned: {df.shape}", flush=True)
        
        processing_status = {"status": "processing", "message": "Encodage de la cible..."}
        df_global = df.copy()
        df = encode_target(df)
        print(f"[LOG] Target encoded", flush=True)
        
        processing_status = {"status": "processing", "message": "Séparation features/cible..."}
        X, y = split_features_target(df)
        print(f"[LOG] Split done: X={X.shape}, y={y.shape}", flush=True)
        
        processing_status = {"status": "processing", "message": "Train/test split..."}
        X_global = X.copy()
        y_global = y.copy()
        X_train, X_test, y_train, y_test = split_data(X, y)
        print(f"[LOG] Train/test split done: {X_train.shape}, {X_test.shape}", flush=True)

        processing_status = {"status": "processing", "message": "Entraînement du modèle..."}
        print(f"[LOG] STARTING MODEL TRAINING", flush=True)
        model = optimize_random_forest(X_train, y_train)
        print(f"[LOG] Model training COMPLETED!", flush=True)

        X_train_global = X_train
        X_test_global = X_test
        y_test_global = y_test
        
        processing_status = {"status": "completed", "message": "Fichier traité avec succès!"}
        print(f"[LOG] File processing COMPLETED", flush=True)
        sys.stdout.flush()
        
    except Exception as e:
        print(f"[ERROR] Processing failed: {str(e)}", flush=True)
        traceback.print_exc()
        sys.stdout.flush()
        processing_status = {"status": "error", "message": str(e)}

@app.route('/', methods=['GET', 'POST'])
def index():
    global processing_status, model, df_global
    biomarkers_list = list(BIOMARKERS_INFO.keys())
    
    if request.method == 'POST':
        try:
            file = request.files.get('file')
            if not file or file.filename == '':
                return render_template('dashboard.html', 
                                     error_message="Aucun fichier sélectionné.",
                                     label_mapping=label_mapping,
                                     biomarkers_list=biomarkers_list), 400
            elif not file.filename.endswith(('.xlsx', '.xls', '.csv')):
                return render_template('dashboard.html',
                                     error_message="Format de fichier invalide.",
                                     label_mapping=label_mapping,
                                     biomarkers_list=biomarkers_list), 400
            else:
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
                file.save(filepath)
                print(f"[LOG] File saved to: {filepath}", flush=True)
                
                # Start processing in background thread
                processing_status = {"status": "processing", "message": "Traitement en cours..."}
                thread = threading.Thread(target=process_file_background, args=(filepath, file.filename))
                thread.daemon = True
                thread.start()
                
                # Return immediately with success
                return render_template('dashboard.html',
                                     predictions=[],  # Empty, will be populated after processing
                                     error_message=None,
                                     label_mapping=label_mapping,
                                     biomarkers_list=biomarkers_list)
        except Exception as e:
            print(f"[ERROR] Upload error: {str(e)}", flush=True)
            traceback.print_exc()
            return render_template('dashboard.html',
                                 error_message=f"Erreur lors du téléchargement: {str(e)}",
                                 label_mapping=label_mapping,
                                 biomarkers_list=biomarkers_list), 500

    # GET request: Check if processing is complete
    if model is not None and df_global is not None:
        # Processing is complete, show dashboard with tabs
        print(f"[LOG] GET request: Processing complete, showing dashboard", flush=True)
        return render_template('dashboard.html',
                             predictions=[0],  # Non-empty list to show tabs
                             error_message=None,
                             label_mapping=label_mapping,
                             biomarkers_list=biomarkers_list)
    else:
        # No processing or still processing
        print(f"[LOG] GET request: No data yet, showing upload form", flush=True)
        return render_template('dashboard.html',
                             predictions=None,
                             error_message=None,
                             label_mapping=label_mapping,
                             biomarkers_list=biomarkers_list)

@app.route('/api/status')
def get_status():
    """Check processing status"""
    return jsonify(processing_status)

# ======================================
# 2. SECTION 1: DESCRIPTION
# ======================================
@app.route('/api/description')
def get_description():
    """Retourne les informations pour la section Description"""
    if df_global is None:
        return jsonify({"error": "Aucun fichier chargé"}), 400
    
    try:
        print(f"[START] Generating description")
        sys.stdout.flush()
        
        # Get biomarkers table
        try:
            biomarkers_table = get_biomarkers_table()
            if biomarkers_table is None:
                biomarkers_table = "<p>Erreur: Impossible de générer le tableau</p>"
            print(f"[OK] Biomarkers table generated (length: {len(str(biomarkers_table))})")
        except Exception as e:
            print(f"[ERROR] Biomarkers table: {str(e)}")
            biomarkers_table = f"<p>Erreur: {str(e)}</p>"
        
        # Get data preview
        try:
            data_preview = get_data_preview(df_global)
            if data_preview is None:
                data_preview = "<p>Erreur: Impossible de générer l'aperçu</p>"
            print(f"[OK] Data preview generated (length: {len(str(data_preview))})")
        except Exception as e:
            print(f"[ERROR] Data preview: {str(e)}")
            data_preview = f"<p>Erreur: {str(e)}</p>"
        
        # Get advanced stats
        try:
            advanced_stats = get_advanced_statistics(df_global)
            if advanced_stats is None:
                advanced_stats = "<p>Erreur: Impossible de générer les statistiques</p>"
            print(f"[OK] Advanced statistics generated (length: {len(str(advanced_stats))})")
        except Exception as e:
            print(f"[ERROR] Advanced stats: {str(e)}")
            advanced_stats = f"<p>Erreur: {str(e)}</p>"
        
        sys.stdout.flush()
        return jsonify({
            "biomarkers_table": str(biomarkers_table),
            "data_preview": str(data_preview),
            "advanced_stats": str(advanced_stats)
        })
    except Exception as e:
        print(f"[ERROR] Description error: {str(e)}")
        traceback.print_exc()
        sys.stdout.flush()
        return jsonify({
            "biomarkers_table": f"<p>Erreur: {str(e)}</p>",
            "data_preview": f"<p>Erreur: {str(e)}</p>",
            "advanced_stats": f"<p>Erreur: {str(e)}</p>"
        }), 500

# ======================================
# 3. SECTION 2: VISUALISATION INTERACTIVE
# ======================================
@app.route('/api/visualization/<biomarker>')
def get_visualization(biomarker):
    """Retourne les visualisations pour un biomarqueur donné"""
    if df_global is None:
        return jsonify({"error": "Aucun fichier chargé"}), 400
    
    if biomarker not in df_global.columns:
        return jsonify({"error": f"Biomarqueur '{biomarker}' non trouvé"}), 400
    
    try:
        print(f"[START] Generating visualization for {biomarker}")
        sys.stdout.flush()
        
        # Générer les trois graphiques
        try:
            hist_path = plot_histogram_biomarker(df_global, biomarker)
            print(f"[OK] Histogram: {hist_path}")
        except Exception as e:
            print(f"[ERROR] Histogram: {str(e)}")
            hist_path = "static/error.png"
        
        try:
            stress_path = plot_biomarker_vs_stress(df_global, biomarker)
            print(f"[OK] Stress curve: {stress_path}")
        except Exception as e:
            print(f"[ERROR] Stress curve: {str(e)}")
            stress_path = "static/error.png"
        
        try:
            density_path = plot_density_curves(df_global, biomarker)
            print(f"[OK] Density curve: {density_path}")
        except Exception as e:
            print(f"[ERROR] Density curve: {str(e)}")
            density_path = "static/error.png"
        
        sys.stdout.flush()
        return jsonify({
            "histogram": "/" + hist_path.replace('\\', '/'),
            "stress_curve": "/" + stress_path.replace('\\', '/'),
            "density_curve": "/" + density_path.replace('\\', '/')
        })
    except Exception as e:
        print(f"[ERROR] Visualization error: {str(e)}")
        traceback.print_exc()
        sys.stdout.flush()
        return jsonify({"error": str(e)}), 500

# ======================================
# 4. SECTION 3: ML ANALYSIS & CONFUSION MATRIX
# ======================================
@app.route('/api/ml-analysis')
def get_ml_analysis():
    """Retourne la matrice de confusion et l'importance des features"""
    global model, X_test_global, y_test_global, X_global
    
    if model is None:
        return jsonify({"error": "Pas de modèle entraîné"}), 400
    
    try:
        print(f"[START] Generating ML analysis")
        sys.stdout.flush()
        
        # Confusion matrix
        try:
            y_pred = model.predict(X_test_global)
            cm = confusion_matrix(y_test_global, y_pred)

            plt.figure(figsize=(7, 6))
            sns.heatmap(cm, annot=True, fmt="d",
                        xticklabels=[label_mapping[i] for i in sorted(label_mapping)],
                        yticklabels=[label_mapping[i] for i in sorted(label_mapping)],
                        cmap="Blues", cbar=False)
            plt.xlabel("Prédit")
            plt.ylabel("Réel")
            plt.title("Matrice de confusion")
            plt.tight_layout()
            
            cm_path = os.path.join('static', 'confusion.png')
            os.makedirs(os.path.dirname(cm_path), exist_ok=True)
            plt.savefig(cm_path, dpi=100, bbox_inches='tight')
            plt.close()
            print(f"[OK] Confusion matrix: {cm_path}")
        except Exception as e:
            print(f"[ERROR] Confusion matrix: {str(e)}")
            traceback.print_exc()
            cm_path = "static/error.png"
        
        # Feature importance
        try:
            importance_path = plot_feature_importance_chart(model, X_global)
            print(f"[OK] Feature importance: {importance_path}")
        except Exception as e:
            print(f"[ERROR] Feature importance: {str(e)}")
            traceback.print_exc()
            importance_path = "static/error.png"
        
        sys.stdout.flush()
        return jsonify({
            "confusion_matrix": "/" + cm_path.replace('\\', '/'),
            "feature_importance": "/" + importance_path.replace('\\', '/')
        })
    except Exception as e:
        print(f"[ERROR] ML analysis error: {str(e)}")
        traceback.print_exc()
        sys.stdout.flush()
        return jsonify({"error": str(e)}), 500

# ======================================
# 5. SECTION 4: ANOVA & REPORTING
# ======================================
@app.route('/api/anova-results')
def get_anova_results():
    """Retourne les résultats de l'analyse ANOVA"""
    if df_global is None:
        return jsonify({"error": "Aucun fichier chargé"}), 400
    
    try:
        print(f"[START] Computing ANOVA results")
        sys.stdout.flush()
        
        anova_df = compute_anova_by_class(df_global)
        
        # Format pour affichage
        anova_html = "<table class='table table-striped table-sm'>"
        anova_html += "<thead><tr><th>Biomarqueur</th><th>F-statistique</th><th>p-value</th><th>Significatif</th></tr></thead><tbody>"
        
        for _, row in anova_df.iterrows():
            badge_class = "bg-success" if row["Significatif"] == "Oui" else "bg-secondary"
            anova_html += f"<tr>"
            anova_html += f"<td>{row['Biomarqueur']}</td>"
            anova_html += f"<td>{row['F_stat']:.4f}</td>"
            anova_html += f"<td>{row['p_value']:.6f}</td>"
            anova_html += f"<td><span class='badge {badge_class}'>{row['Significatif']}</span></td>"
            anova_html += "</tr>"
        
        anova_html += "</tbody></table>"
        
        print(f"[OK] ANOVA computation completed")
        sys.stdout.flush()
        
        return jsonify({
            "anova_table": anova_html,
            "anova_data": anova_df.to_dict(orient='records')
        })
    except Exception as e:
        print(f"[ERROR] ANOVA error: {str(e)}")
        traceback.print_exc()
        sys.stdout.flush()
        return jsonify({"error": str(e)}), 500

# ======================================
# 6. SECTION 5: VLM PSYCHOLOGICAL STATE
# ======================================
@app.route('/api/vlm-analysis', methods=['POST'])
def vlm_analysis():
    """Analyze crab psychological state from image using VLM"""
    global vlm_model, vlm_model_loading, vlm_model_ready, vlm_model_error
    
    try:
        # Check if file was uploaded
        if 'image' not in request.files:
            return jsonify({"error": "Aucune image fournie"}), 400
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({"error": "Aucune image sélectionnée"}), 400
        
        # Check file extension
        allowed_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif'}
        file_ext = os.path.splitext(file.filename)[1].lower()
        if file_ext not in allowed_extensions:
            return jsonify({"error": "Format d'image non autorisé. Utilisez: JPG, PNG, BMP, GIF"}), 400
        
        print(f"[VLM] Processing image: {file.filename}", flush=True)
        
        # Check if model is still loading
        if vlm_model_loading:
            print(f"[VLM] Model still loading, waiting...", flush=True)
            # Wait up to 3 minutes for model to load
            start_time = time.time()
            while vlm_model_loading and (time.time() - start_time) < 180:
                time.sleep(1)
            
            if vlm_model_loading:
                return jsonify({
                    "error": "Le modèle met trop de temps à charger. Veuillez réessayer dans quelques minutes."
                }), 408
        
        # Check if model failed to load
        if vlm_model_error:
            return jsonify({
                "error": f"Erreur lors du chargement du modèle: {vlm_model_error}"
            }), 500
        
        # Initialize VLM model on first use if not already loading
        if vlm_model is None and not vlm_model_loading:
            print(f"[VLM] Initializing VLM model (this may take 1-2 minutes)...", flush=True)
            sys.stdout.flush()
            # Enable GPU and 4-bit quantization for better performance and accuracy
            vlm_model = BlueCrabVLM(use_4bit=True)  # Enable 4-bit for memory efficiency
            vlm_model_ready = True
            print(f"[VLM] Model initialized successfully with GPU acceleration!", flush=True)
        
        # Save uploaded image temporarily
        image_path = os.path.join(app.config['UPLOAD_FOLDER'], f"vlm_{file.filename}")
        file.save(image_path)
        print(f"[VLM] Image saved to: {image_path}", flush=True)
        sys.stdout.flush()
        
        # Run stress report
        print(f"[VLM] Running stress analysis...", flush=True)
        report = vlm_model.stress_report(image_path)
        
        # Check if validation failed
        if "error" in report:
            print(f"[VLM] Validation error: {report['error']}", flush=True)
            return jsonify({
                "success": False,
                "error": report["error"]
            }), 400
        
        # Format response
        analysis_results = []
        for entry in report["answers"]:
            analysis_results.append({
                "question": entry["question"],
                "answer": entry["answer"]
            })
        
        print(f"[VLM] Analysis completed successfully", flush=True)
        sys.stdout.flush()
        
        return jsonify({
            "success": True,
            "image_name": file.filename,
            "results": analysis_results
        })
    
    except Exception as e:
        print(f"[VLM ERROR] {str(e)}", flush=True)
        traceback.print_exc()
        sys.stdout.flush()
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

# ======================================
# 7. ROUTE CONFUSION (existante)
# ======================================
@app.route('/confusion')
def confusion():
    global model, X_test_global, y_test_global, label_mapping
    if model is None:
        return "Pas de modèle entraîné !"

    y_pred = model.predict(X_test_global)
    cm = confusion_matrix(y_test_global, y_pred)

    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt="d",
                xticklabels=[label_mapping[i] for i in sorted(label_mapping)],
                yticklabels=[label_mapping[i] for i in sorted(label_mapping)],
                cmap="Blues")
    plt.xlabel("Prédit")
    plt.ylabel("Réel")
    plt.title("Matrice de confusion")
    img_path = os.path.join('static', 'confusion.png')
    os.makedirs(os.path.dirname(img_path), exist_ok=True)
    plt.savefig(img_path, dpi=100, bbox_inches='tight')
    plt.close()
    return render_template('confusion.html', img_path='/' + img_path.replace('\\', '/'))

# ======================================
# 8. LANCEMENT FLASK
# ======================================

@app.route('/debug/vlm')
def vlm_debug_dashboard():
    """VLM Model Debug Dashboard"""
    return render_template('vlm_debug_dashboard.html')

@app.route('/api/vlm-model-status')
def vlm_model_status():
    """Check VLM model loading status"""
    global vlm_model_loading, vlm_model_ready, vlm_model_error
    
    if vlm_model_error:
        return jsonify({
            "status": "error",
            "message": f"Erreur du modèle: {vlm_model_error}"
        })
    elif vlm_model_loading:
        return jsonify({
            "status": "loading",
            "message": "Le modèle VLM est en cours d'initialisation... (1-2 minutes)"
        })
    elif vlm_model_ready:
        return jsonify({
            "status": "ready",
            "message": "Le modèle VLM est prêt"
        })
    else:
        return jsonify({
            "status": "not_initialized",
            "message": "Le modèle VLM n'a pas été initialisé"
        })

@app.route('/api/vlm-model-debug')
def vlm_model_debug():
    """Detailed debug information about VLM model status"""
    global vlm_model_loading, vlm_model_ready, vlm_model_error, vlm_model, vlm_model_init_start_time
    import torch
    
    # Calculate elapsed time
    elapsed_time = None
    if vlm_model_init_start_time:
        elapsed_time = time.time() - vlm_model_init_start_time
    
    debug_info = {
        "status": {
            "loading": vlm_model_loading,
            "ready": vlm_model_ready,
            "has_error": vlm_model_error is not None,
            "initialized": vlm_model is not None
        },
        "timing": {
            "initialization_started": vlm_model_init_start_time,
            "elapsed_seconds": elapsed_time,
            "timestamp": time.strftime('%Y-%m-%d %H:%M:%S')
        },
        "error": vlm_model_error,
        "system": {
            "cuda_available": torch.cuda.is_available(),
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "torch_version": torch.__version__,
            "python_version": sys.version.split()[0]
        },
        "model": {
            "type": type(vlm_model).__name__ if vlm_model else None,
            "device": vlm_model.device if vlm_model else None,
            "model_id": vlm_model.model_id if vlm_model else None
        }
    }
    
    if vlm_model and torch.cuda.is_available():
        debug_info["gpu_memory"] = {
            "allocated_mb": torch.cuda.memory_allocated() / 1024**2,
            "reserved_mb": torch.cuda.memory_reserved() / 1024**2
        }
    
    return jsonify(debug_info)


if __name__ == "__main__":
    # Start VLM model initialization in background on startup
    print("\n" + "="*60)
    print("DÉMARRAGE DU SERVEUR FLASK")
    print("="*60)
    print("[INFO] Lancement du serveur Flask...")
    print("[INFO] Le modèle VLM sera chargé en arrière-plan...")
    print("="*60 + "\n")
    
    vlm_thread = threading.Thread(target=initialize_vlm_model_background, daemon=True)
    vlm_thread.start()
    
    # Run Flask with increased timeout
    app.run(
        debug=True,
        host='0.0.0.0',
        port=5000,
        use_reloader=False,  # Disable reloader to avoid double initialization
        threaded=True
    )
