"""
reader.py -- Extraction de texte via EasyOCR.
Supporte le francais et l'anglais par defaut.
Inclut un preprocessing image pour ameliorer la detection
sur les panneaux, affiches et textes a faible contraste.
"""

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)

OCR_LANGUAGES      = ["fr", "en"]
OCR_CONF_THRESHOLD = 0.35   # abaisse pour capturer plus de texte sur panneaux
OCR_MIN_LENGTH     = 1      # longueur minimale du texte detecte


def _preprocess_for_ocr(img_bgr: np.ndarray) -> list[np.ndarray]:
    """
    Genere plusieurs versions preprocessees de l'image.
    EasyOCR sera lance sur chaque version — les resultats sont fusionnes.
    Cette approche multi-pass maximise la detection sur panneaux/affiches.
    """
    variants = []

    # Version 1 : RGB standard (baseline)
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    variants.append(rgb)

    # Version 2 : image agrandie x2 (meilleur pour petits textes)
    h, w = img_bgr.shape[:2]
    if max(h, w) < 1200:
        upscaled = cv2.resize(img_bgr, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
        variants.append(cv2.cvtColor(upscaled, cv2.COLOR_BGR2RGB))

    # Version 3 : contraste ameliore via CLAHE
    lab   = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l_eq  = clahe.apply(l)
    lab_eq = cv2.merge([l_eq, a, b])
    contrast = cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)
    variants.append(cv2.cvtColor(contrast, cv2.COLOR_BGR2RGB))

    # Version 4 : grayscale avec threshold adaptatif (panneaux blanc/noir)
    gray    = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    thresh  = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 11, 2
    )
    # Convertit en RGB 3 canaux pour EasyOCR
    thresh_rgb = cv2.cvtColor(thresh, cv2.COLOR_GRAY2RGB)
    variants.append(thresh_rgb)

    return variants


def read_text(image_path: str) -> list[dict[str, Any]]:
    """
    Extrait le texte visible dans une image avec preprocessing multi-pass.

    Args:
        image_path: Chemin vers l'image cible.

    Returns:
        [{"text": str, "confidence": float}]
        Trie par confiance decroissante, dedoublonne automatiquement.
    """
    try:
        import easyocr
    except ImportError as exc:
        logger.error("[reader] Import manquant : %s", exc)
        return []

    path = Path(image_path)
    if not path.exists():
        logger.error("[reader] Image introuvable : %s", image_path)
        return []

    try:
        img_bgr = cv2.imread(str(path))
        if img_bgr is None:
            logger.error("[reader] cv2 ne peut pas lire : %s", image_path)
            return []

        # Une seule instance EasyOCR pour toutes les passes (evite rechargement)
        reader = easyocr.Reader(OCR_LANGUAGES, gpu=False, verbose=False)

        # Preprocessing multi-pass
        image_variants = _preprocess_for_ocr(img_bgr)

        # Collecte tous les textes de toutes les variantes
        raw_texts: dict[str, float] = {}   # {text_lower: best_confidence}

        for variant in image_variants:
            try:
                raw = reader.readtext(variant, detail=1)
                for item in raw:
                    if len(item) == 3:
                        _bbox, text, confidence = item
                    elif len(item) == 2:
                        _bbox, text = item
                        confidence  = 1.0
                    else:
                        continue

                    text = str(text).strip()
                    if not text or len(text) < OCR_MIN_LENGTH:
                        continue
                    if float(confidence) < OCR_CONF_THRESHOLD:
                        continue

                    # Deduplication : garde la meilleure confiance par texte
                    key = text.lower()
                    if key not in raw_texts or confidence > raw_texts[key]:
                        raw_texts[key] = float(confidence)

            except Exception as exc:
                logger.debug("[reader] Variante ignoree : %s", exc)
                continue

        # Construction du resultat final
        texts: list[dict[str, Any]] = [
            {"text": text, "confidence": round(conf, 4)}
            for text, conf in raw_texts.items()
        ]

        # Tri par confiance decroissante
        texts.sort(key=lambda t: t["confidence"], reverse=True)

        logger.info("[reader] %d segment(s) de texte extrait(s)", len(texts))
        return texts

    except Exception as exc:
        logger.exception("[reader] Erreur inattendue : %s", exc)
        return []