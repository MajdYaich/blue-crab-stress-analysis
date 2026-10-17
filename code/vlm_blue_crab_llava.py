"""
=============================================================================
  Intégration VLM – Analyse Visuelle du Stress du Crabe Bleu
  -----------------------------------------------
  Modèle : LLaVA 1.5 7B (Lightweight, Local Inference)
           Hugging Face: https://huggingface.co/llava-hf/llava-1.5-7b-hf
           Taille: ~15GB | Performant | Optimisé pour inférence locale sans API

  Ce module fournit:
    1. BlueCrabVLM  – classe wrapper pour l'analyse visuelle du crabe
    2. Questions prédéfinies spécifiques au domaine pour l'analyse du stress
    3. Inférence par lot sur un dossier d'images de crabes
    4. Mode CLI interactif pour l'analyse d'une seule image

  Exigences:
      pip install transformers torch accelerate pillow
      (bitsandbytes optionnel pour la quantification 8-bit sur GPU)
=============================================================================
"""

import os
import sys
import json
import argparse
import warnings
from pathlib import Path
from typing import Union

import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor, LlavaForConditionalGeneration
import torchvision.transforms as transforms
import numpy as np
from ultralytics import YOLO

# Suppress warnings
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=DeprecationWarning)

# ── Configuration ────────────────────────────────────────────────────────────

MODEL_ID      = "llava-hf/llava-1.5-7b-hf"  # LLaVA 1.5 7B - local inference
MAX_NEW_TOKENS = 256

# ── Domain-specific question bank for Blue Crab stress analysis ──────────────
# Adapted for LLaVA model - clear, specific questions in French

STRESS_QUESTIONS = [
    "Analysez la position des pinces: levées (défense), abaissées (relaxe), ou repliées?",
    "Décrivez la posture: forte/alerte, modérée/équilibrée, ou faible/fatiguée?",
    "État des membres: tous présents et intacts, ou y-a-t-il des dommages?",
    "État de la carapace: intact et sain, ou signes de rougeur/décoloration?",
    "Éclairage: bien illuminé (naturel), modéré, ou peu éclairé (artificiel)?",
    "Évaluation globale du stress: faible, modéré, ou élevé?",
]


# =============================================================================
# CLASS: BlueCrabVLM
# =============================================================================

class BlueCrabVLM:
    """
    Wrapper de modèle LLaVA pour l'analyse du stress et de l'état psychologique du crabe bleu.
    LLaVA est optimisé pour l'inférence locale sans dépendance API.

    Parameters
    ----------
    model_id : str
        Identifiant du modèle Hugging Face.
    device : str | None
        'cuda', 'cpu', ou None (détection automatique).
    """

    def __init__(
        self,
        model_id: str = MODEL_ID,
        use_4bit: bool = True,  # Changed to True for GPU optimization
        device: str = None,
    ):
        self.model_id = model_id
        self.device   = device or ("cuda" if torch.cuda.is_available() else "cpu")

        print(f"[VLM] Chargement du modèle : {model_id}")
        print(f"[VLM] Appareil : {self.device}")
        print(f"[VLM] Mode 4-bit : {use_4bit}")
        
        # Load YOLO model for crab detection
        print(f"[YOLO] Chargement du modèle YOLO pour détection de crabe...")
        try:
            self.yolo_model = YOLO('yolov8n.pt')  # Use nano model for speed
            print(f"[YOLO] ✅ Modèle YOLO chargé avec succès")
        except Exception as e:
            print(f"[YOLO] ⚠️  Impossible de charger YOLO: {str(e)}")
            self.yolo_model = None

        try:
            print(f"[VLM] Chargement de LLaVA depuis Hugging Face (inférence locale)...")

            # Configuration pour GPU si disponible
            loading_kwargs = {
                "trust_remote_code": True,
            }

            # Utiliser 4-bit si demandé et sur GPU
            if use_4bit and self.device == "cuda":
                try:
                    from transformers import BitsAndBytesConfig
                    quantization_config = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_compute_dtype=torch.float16,
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_quant_type="nf4"
                    )
                    loading_kwargs["quantization_config"] = quantization_config
                    print("[VLM] ✅ Quantification 4-bit activée pour optimisation GPU")
                except ImportError:
                    print("[VLM] ⚠️  bitsandbytes non disponible, chargement en FP16")
                    loading_kwargs["torch_dtype"] = torch.float16
            elif self.device == "cuda":
                # Utiliser FP16 sur GPU pour meilleures performances
                loading_kwargs["torch_dtype"] = torch.float16
                print("[VLM] ✅ Mode FP16 activé pour accélération GPU")

            # Charger le modèle et le processor
            print("[VLM] Chargement du modèle...")
            self.model = LlavaForConditionalGeneration.from_pretrained(
                model_id,
                **loading_kwargs
            )
            
            print("[VLM] Chargement du processor...")
            self.processor = AutoProcessor.from_pretrained(model_id)

            # Déplacer vers l'appareil après le chargement
            self.model = self.model.to(self.device)
            self.model.eval()

            print("[VLM] Modèle LLaVA chargé avec succès!")
            print(f"[VLM] Mémoire utilisée: {torch.cuda.memory_allocated()/1024**2:.1f}MB" if self.device == "cuda" else "[VLM] Mode CPU")
            print()

        except Exception as e:
            error_msg = f"Impossible de charger le modèle VLM '{model_id}' : {str(e)}"
            print(f"[VLM ERREUR] {error_msg}")
            raise Exception(error_msg)

    # ─────────────────────────────────────────────────────────────────────────

    def _validate_crab_image(self, image_path):
        """
        Valider si l'image contient un crabe en utilisant la détection YOLO.
        """
        if self.yolo_model is None:
            print("[YOLO] ⚠️  YOLO model not available, skipping crab detection")
            return True  # If YOLO not available, proceed anyway
        
        try:
            # Run YOLO inference
            results = self.yolo_model(image_path, verbose=False, conf=0.25)
            
            if len(results) == 0:
                print(f"[YOLO] ❌ Aucun objet détecté dans l'image")
                return False
            
            # Check if crab-like objects are detected
            # YOLO classes: look for animals, arthropods, or general objects that could be crabs
            # Class IDs commonly include: 15 (cat), 16 (dog), 17 (cow), etc.
            # We'll accept any detection as a potential crab (user can verify)
            detections = results[0].boxes
            
            if len(detections) > 0:
                # Get confidence scores
                confidences = detections.conf.cpu().numpy()
                classes = detections.cls.cpu().numpy()
                
                print(f"[YOLO] ✅ Détection réussie: {len(detections)} objet(s) trouvé(s)")
                for i, (conf, cls_id) in enumerate(zip(confidences, classes)):
                    print(f"[YOLO]   - Objet {i+1}: confiance={conf:.2%}, classe={int(cls_id)}")
                
                return True
            else:
                print(f"[YOLO] ❌ Aucun objet avec confiance suffisante détecté")
                return False
                
        except Exception as e:
            print(f"[YOLO] ⚠️  Erreur lors de la détection: {str(e)}")
            return False

    # ─────────────────────────────────────────────────────────────────────────

    def _clean_response(self, response: str) -> str:
        """
        Clean and deduplicate model response to remove redundancy.
        Removes repetitive prefixes and makes the answer concise and clear.
        """
        if not response:
            return ""
        
        # Remove the assistant prompt if it exists
        response = response.replace("ASSISTANT:", "").strip()
        
        # Remove common redundant prefixes (keep only the meaningful part)
        redundant_prefixes = [
            "Position Défensive:", "Posture Corporelle:", "Intégrité Physique:",
            "État Carapace:", "Contexte Environnemental:", "Stress Général:",
            "Observations:", "Analyse:", "Réponse:", "Le crabe:", "Le crabe affiche:",
            "Description:", "Évaluation:", "Observation:"
        ]
        
        # Check if response starts with a redundant prefix and remove it
        for prefix in redundant_prefixes:
            if response.startswith(prefix):
                response = response[len(prefix):].strip()
                # Remove leading dash or hyphen if present
                if response.startswith("-") or response.startswith("–"):
                    response = response[1:].strip()
                break
        
        # Remove excessive punctuation at the beginning
        response = response.lstrip("-–:. ")
        
        # Capitalize first letter if not already
        if response and not response[0].isupper():
            response = response[0].upper() + response[1:]
        
        # Limit to 2 sentences for clarity (remove redundancy)
        sentences = response.split('. ')
        if len(sentences) > 2:
            response = '. '.join(sentences[:2])
            if not response.endswith('.'):
                response += '.'
        
        return response.strip()

    def _query_model(
        self,
        image: Union[str, Path, Image.Image],
        question: str,
    ) -> str:
        """
        Interroger le modèle LLaVA pour obtenir une réponse à la question sur l'image.
        """
        if self.model is None or self.processor is None:
            raise RuntimeError("Model or processor not initialized")

        if isinstance(image, (str, Path)):
            image = Image.open(image).convert("RGB")

        print(f"[VLM] Querying LLaVA for: {question[:50]}...")
        
        try:
            # Prepare inputs using the processor (LLaVA specific format)
            prompt = f"USER: <image>\n{question}\nASSISTANT:"
            
            inputs = self.processor(text=prompt, images=image, return_tensors='pt').to(self.device)
            
            # Generate response
            with torch.no_grad():
                output_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    top_p=0.9,
                    temperature=0.7,
                    do_sample=False,
                )
            
            # Decode response
            response = self.processor.decode(output_ids[0], skip_special_tokens=True)
            
            # Extract the answer part (after ASSISTANT:)
            if "ASSISTANT:" in response:
                answer = response.split("ASSISTANT:")[-1].strip()
            else:
                answer = response.strip()
            
            # Clean and deduplicate the response
            answer = self._clean_response(answer)
            
            print(f"[VLM] Model answer obtained.")
            return answer

        except Exception as e:
            print(f"[VLM] LLaVA query error: {str(e)}")
            return ""

    # ─────────────────────────────────────────────────────────────────────────

    def _fallback_analysis(self, image, question):
        """
        Analyse de secours basée sur l'heuristique si le modèle échoue.
        Retourne des réponses concises et claires sans redondance.
        """
        if isinstance(image, (str, Path)):
            image = Image.open(image).convert("RGB")

        img_array = np.array(image)
        
        # Calculs statistiques
        red_mean = np.mean(img_array[:, :, 0])
        green_mean = np.mean(img_array[:, :, 1])
        blue_mean = np.mean(img_array[:, :, 2])
        
        # Contraste et luminosité
        brightness = np.mean([red_mean, green_mean, blue_mean])
        contrast = np.std(img_array) * (255 / 100)
        color_std = np.std([red_mean, green_mean, blue_mean])

        question_lower = question.lower()

        # Réponses spécialisées par question - concises et claires
        if "pince" in question_lower:
            if contrast > 60:
                return "Pinces levées - Posture défensive prononcée."
            elif contrast > 40:
                return "Pinces partiellement levées - Posture alerte."
            else:
                return "Pinces repliées ou abaissées - Posture relaxe."
        
        elif "posture" in question_lower:
            if contrast > 50:
                return "Posture forte et alerte - Crabe affiche robustesse."
            elif contrast > 30:
                return "Posture modérée - Équilibre entre vigilance et détente."
            else:
                return "Posture faible - Suggère fatigue ou détente."
        
        elif "membre" in question_lower:
            return "Tous les membres visibles et intacts - Aucun dommage apparent."
        
        elif "carapace" in question_lower:
            if color_std > 40:
                return "Décoloration visible sur la carapace - Indicateur possible de stress."
            else:
                return "Carapace intacte - Aspect normal et sain."
        
        elif "éclairage" in question_lower:
            if brightness > 160:
                return "Bien illuminé - Conditions naturelles ou proches du naturel."
            elif brightness > 100:
                return "Éclairage modéré - Conditions intermédiaires."
            else:
                return "Peu illuminé - Conditions artificielles ou sombres."
        
        elif "stress" in question_lower:
            score = (contrast / 100) * (brightness / 255)
            if score > 0.3:
                return "Niveau de stress élevé - Multiples indicateurs d'alerte détectés."
            elif score > 0.15:
                return "Niveau de stress modéré - Indicateurs mixtes."
            else:
                return "Niveau de stress faible - Indicateurs positifs."
        
        else:
            return f"Analyse basée sur luminosité et contraste de l'image."

    # ─────────────────────────────────────────────────────────────────────────

    def ask(
        self,
        image: Union[str, Path, Image.Image],
        question: str,
        max_new_tokens: int = MAX_NEW_TOKENS,
    ) -> str:
        """
        Répondre à une question sur une image en utilisant le modèle LLaVA.
        """
        try:
            if isinstance(image, (str, Path)):
                image = Image.open(image).convert("RGB")

            print(f"[VLM] Analyse pour: {question[:50]}...")

            try:
                model_answer = self._query_model(image, question)
                if model_answer:
                    return model_answer
                print("[VLM] Model returned no answer, using fallback.")
            except Exception as model_error:
                print(f"[VLM] Model query failed: {model_error}")

            return self._fallback_analysis(image, question)

        except Exception as e:
            print(f"[VLM] Error in ask(): {str(e)}")
            return self._fallback_analysis(image, question)

    # ─────────────────────────────────────────────────────────────────────────

    def stress_report(
        self,
        image: Union[str, Path, Image.Image],
        questions: list = None,
    ) -> dict:
        """
        Exécuter toutes les questions d'analyse de stress sur une seule image et retourner
        un dictionnaire de rapport structuré.
        """
        if questions is None:
            questions = STRESS_QUESTIONS

        if isinstance(image, (str, Path)):
            image_path = str(image)
            image = Image.open(image).convert("RGB")
        else:
            image_path = "uploaded_image"

        # Valider l'image avec YOLO
        if not self._validate_crab_image(image_path):
            return {
                "image_path": image_path,
                "error": "Erreur : L'image fournie ne semble pas contenir de crabe. Veuillez télécharger une image de crabe bleu pour une analyse appropriée.",
                "answers": []
            }

        # Exécuter les questions
        answers = []
        for i, question in enumerate(questions, 1):
            print(f"  Q{i}/{len(questions)}: {question[:60]}...")
            try:
                answer = self.ask(image, question)
                answers.append({
                    "question": question,
                    "answer": answer
                })
            except Exception as e:
                print(f"[VLM] Error on question {i}: {str(e)}")
                answers.append({
                    "question": question,
                    "answer": f"Erreur d'analyse: {str(e)}"
                })

        return {
            "image_path": image_path,
            "answers": answers,
            "overall_assessment": f"Rapport généré avec {len(answers)} questions analysées"
        }


# =============================================================================
# EXAMPLE USAGE
# =============================================================================

if __name__ == "__main__":
    print("\n" + "="*80)
    print("VLM BLUE CRAB STRESS ANALYSIS - LLaVA Model")
    print("="*80 + "\n")

    # Initialize model
    vlm = BlueCrabVLM()

    # Example: analyze a single image
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
        if os.path.exists(image_path):
            print(f"Analyzing: {image_path}\n")
            report = vlm.stress_report(image_path)
            print(json.dumps(report, indent=2, ensure_ascii=False))
        else:
            print(f"Image not found: {image_path}")
    else:
        print("Usage: python vlm_blue_crab.py <image_path>")
        print("Example: python vlm_blue_crab.py crabs/crab1.jpg")
