"""
detector.py — Détection d'objets via YOLOv8n (Ultralytics).
Estime la distance relative depuis la surface de la bounding box.
"""

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Seuils de distance basés sur le ratio surface_bbox / surface_image
_NEAR_RATIO   = 0.10   # > 10% de l'image -> proche
_MEDIUM_RATIO = 0.03   # 3-10% -> moyen  |  < 3% -> loin


def _estimate_distance(box_area: float, image_area: float) -> str:
    ratio = box_area / image_area if image_area > 0 else 0
    if ratio >= _NEAR_RATIO:
        return "near"
    if ratio >= _MEDIUM_RATIO:
        return "medium"
    return "far"


def detect_objects(
    image_path: str,
    conf_threshold: float = 0.40,
    model_name: str = "yolov8n.pt",
) -> list[dict[str, Any]]:
    """
    Detecte les objets dans une image.

    Args:
        image_path:      Chemin vers l'image cible.
        conf_threshold:  Seuil de confiance minimum (0-1).
        model_name:      Poids YOLOv8 (nano par defaut = CPU-friendly).

    Returns:
        [{"label": str, "confidence": float, "distance": str}]
        Trie par proximite (near -> far) pour prioriser la securite.
    """
    try:
        import cv2
        from ultralytics import YOLO
    except ImportError as exc:
        logger.error("[detector] Import manquant : %s", exc)
        return []

    path = Path(image_path)
    if not path.exists():
        logger.error("[detector] Image introuvable : %s", image_path)
        return []

    try:
        model = YOLO(model_name)

        # verbose=False -> supprime les logs Ultralytics
        results = model(str(path), conf=conf_threshold, verbose=False)

        img = cv2.imread(str(path))
        if img is None:
            logger.error("[detector] cv2 ne peut pas lire : %s", image_path)
            return []

        h, w = img.shape[:2]
        image_area = float(h * w)

        detections: list[dict[str, Any]] = []
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                box_area = (x2 - x1) * (y2 - y1)

                detections.append({
                    "label":      result.names[int(box.cls[0])],
                    "confidence": round(float(box.conf[0]), 4),
                    "distance":   _estimate_distance(box_area, image_area),
                })

        # Objets proches en premier (priorite obstacles)
        _order = {"near": 0, "medium": 1, "far": 2}
        detections.sort(key=lambda d: _order[d["distance"]])

        logger.info("[detector] %d objet(s) detecte(s)", len(detections))
        return detections

    except Exception as exc:
        logger.exception("[detector] Erreur inattendue : %s", exc)
        return []