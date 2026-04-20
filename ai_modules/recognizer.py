"""
recognizer.py -- Reconnaissance faciale via DeepFace (ArcFace backend).
Remplace InsightFace -- zero compilation, compatible Python 3.12 + Windows.

Structure attendue :
  base_data/known_faces/
      Alice/
          photo1.jpg
      Bob/
          photo1.jpg
"""

import logging
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

FACES_DB_DIR      = Path("base_data/known_faces")
SIMILARITY_THRESH = 0.30  # seuil cosinus pour valider une identite
DEEPFACE_MODEL    = "ArcFace"   # meme modele qu'InsightFace, memes performances
DEEPFACE_DETECTOR = "opencv"    # detecteur CPU-friendly (alt: "retinaface" plus precis)


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Similarite cosinus entre deux embeddings."""
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


def _get_embedding(image_path: str) -> np.ndarray | None:
    """
    Extrait l'embedding ArcFace d'un visage depuis une image.
    Retourne None si aucun visage detecte ou erreur.
    """
    from deepface import DeepFace

    try:
        result = DeepFace.represent(
            img_path=image_path,
            model_name=DEEPFACE_MODEL,
            detector_backend=DEEPFACE_DETECTOR,
            enforce_detection=True,
        )
        if result:
            return np.array(result[0]["embedding"])
    except Exception as exc:
        logger.debug("[recognizer] Pas de visage dans %s : %s", image_path, exc)
    return None


def _build_face_db() -> dict[str, np.ndarray]:
    """
    Parcourt FACES_DB_DIR et calcule un embedding moyen par identite.
    Retourne dict {nom: embedding_moyen}.
    """
    db: dict[str, np.ndarray] = {}

    if not FACES_DB_DIR.exists():
        logger.warning(
            "[recognizer] Dossier '%s' absent -- reconnaissance desactivee.", FACES_DB_DIR
        )
        return db

    for person_dir in sorted(FACES_DB_DIR.iterdir()):
        if not person_dir.is_dir():
            continue

        name = person_dir.name
        embeddings: list[np.ndarray] = []

        for img_path in list(person_dir.glob("*.jpg")) + list(person_dir.glob("*.png")):
            emb = _get_embedding(str(img_path))
            if emb is not None:
                embeddings.append(emb)

        if embeddings:
            db[name] = np.mean(embeddings, axis=0)
            logger.debug("[recognizer] '%s' : %d photo(s) chargee(s)", name, len(embeddings))

    logger.info("[recognizer] Base faciale : %d identite(s)", len(db))
    return db


def recognize_faces(image_path: str) -> list[dict[str, Any]]:
    """
    Detecte et identifie les visages dans une image.

    Args:
        image_path: Chemin vers l'image cible.

    Returns:
        [{"name": str, "confidence": float}]
        name="Unknown" si aucune correspondance > seuil.
    """
    try:
        from deepface import DeepFace
    except ImportError as exc:
        logger.error("[recognizer] Import manquant -- installe deepface : %s", exc)
        return []

    path = Path(image_path)
    if not path.exists():
        logger.error("[recognizer] Image introuvable : %s", image_path)
        return []

    try:
        # enforce_detection=False -> retourne [] si aucun visage au lieu de planter
        all_faces = DeepFace.represent(
            img_path=str(path),
            model_name=DEEPFACE_MODEL,
            detector_backend=DEEPFACE_DETECTOR,
            enforce_detection=False,
        )

        if not all_faces:
            logger.info("[recognizer] Aucun visage detecte dans l'image.")
            return []

        db = _build_face_db()
        results: list[dict[str, Any]] = []

        for face_data in all_faces:
            face_emb   = np.array(face_data["embedding"])
            best_name  = "Unknown"
            best_score = 0.0

            for name, ref_emb in db.items():
                score = _cosine_sim(face_emb, ref_emb)
                if score > best_score:
                    best_score = score
                    best_name  = name

            if best_score < SIMILARITY_THRESH:
                best_name = "Unknown"

            results.append({
                "name":       best_name,
                "confidence": round(best_score, 4),
            })

        logger.info("[recognizer] %d visage(s) analyse(s)", len(results))
        return results

    except Exception as exc:
        logger.exception("[recognizer] Erreur inattendue : %s", exc)
        return []