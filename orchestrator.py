"""
orchestrator.py -- Point d'entree principal du systeme d'assistance visuelle.

Pipeline :
  1. Validation de l'image d'entree
  2. Execution parallele : detection + reconnaissance + OCR
  3. Fusion des resultats en JSON structure
  4. Generation de narration via Groq LLM
  5. Sauvegarde du JSON de narration pour audit
  6. Synthese vocale -> output_audio/result.mp3

Usage :
  python orchestrator.py
  python orchestrator.py --image test_images/autre_image.jpg
"""

import asyncio
import json
import logging
import sys
import time
from datetime import datetime

from typing import Any

from dotenv import load_dotenv
from pathlib import Path

# Cherche .env dans le dossier du script, peu importe d'où on lance
load_dotenv(dotenv_path=Path(__file__).parent / ".env")

from ai_modules import detect_objects, recognize_faces, read_text
from llm_service  import generate_narration
from tts_service  import text_to_speech

# ── Configuration du logging ────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Chemins par defaut ───────────────────────────────────────────────────────
DEFAULT_IMAGE    = Path("test_images/test_image.jpg")
LLM_OUTPUT_DIR   = Path("llm_outputs")
AUDIO_OUTPUT_DIR = Path("output_audio")


# ── Wrappers asyncio (les modeles ML sont synchrones) ───────────────────────

async def _run_detector(image_path: str) -> list[dict[str, Any]]:
    """Execution de YOLOv8 dans un thread pour ne pas bloquer la boucle."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, detect_objects, image_path)


async def _run_recognizer(image_path: str) -> list[dict[str, Any]]:
    """Execution d'InsightFace dans un thread."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, recognize_faces, image_path)


async def _run_reader(image_path: str) -> list[dict[str, Any]]:
    """Execution d'EasyOCR dans un thread."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, read_text, image_path)


# ── Sauvegarde audit ─────────────────────────────────────────────────────────

def _save_narration_log(scene: dict[str, Any], narration: str) -> None:
    """Sauvegarde le JSON de la scene + narration pour audit/debug."""
    try:
        LLM_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        log_path = LLM_OUTPUT_DIR / "narration_test.json"

        payload = {
            "timestamp":  datetime.utcnow().isoformat() + "Z",
            "scene":      scene,
            "narration":  narration,
        }

        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

        logger.info("[orchestrator] Log sauvegarde : %s", log_path)
    except Exception as exc:
        logger.warning("[orchestrator] Impossible de sauvegarder le log : %s", exc)


# ── Pipeline principal ───────────────────────────────────────────────────────

async def run_pipeline(image_path: str) -> dict[str, Any]:
    """
    Execute le pipeline complet d'assistance visuelle.

    Args:
        image_path: Chemin vers l'image a analyser.

    Returns:
        Dict avec les cles : scene, narration, audio_path, duration_sec.
    """
    path = Path(image_path)

    # Validation de l'image
    if not path.exists():
        logger.error("[orchestrator] Image introuvable : %s", image_path)
        sys.exit(1)

    if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        logger.error("[orchestrator] Format non supporte : %s", path.suffix)
        sys.exit(1)

    logger.info("[orchestrator] Demarrage analyse : %s", path.name)
    t0 = time.perf_counter()

    # ── Etape 1 : execution parallele des 3 modules ──────────────────────────
    logger.info("[orchestrator] Execution parallele : detection / reconnaissance / OCR ...")

    objects, faces, texts = await asyncio.gather(
        _run_detector(str(path)),
        _run_recognizer(str(path)),
        _run_reader(str(path)),
        return_exceptions=False,   # les exceptions remontent proprement
    )

    elapsed_vision = time.perf_counter() - t0
    logger.info(
        "[orchestrator] Vision terminee en %.2fs | objets=%d  visages=%d  textes=%d",
        elapsed_vision, len(objects), len(faces), len(texts),
    )

    # ── Etape 2 : fusion JSON ────────────────────────────────────────────────
    scene: dict[str, Any] = {
        "objects": objects or [],
        "faces":   faces   or [],
        "text":    texts   or [],
    }

    # ── Etape 3 : generation de la narration LLM ────────────────────────────
    logger.info("[orchestrator] Envoi a Groq LLM ...")
    narration = await asyncio.get_event_loop().run_in_executor(
        None, generate_narration, scene
    )
    logger.info("[orchestrator] Narration : %s", narration)

    # ── Etape 4 : sauvegarde log ─────────────────────────────────────────────
    _save_narration_log(scene, narration)

    # ── Etape 5 : synthese vocale ────────────────────────────────────────────
    AUDIO_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    audio_path = str(AUDIO_OUTPUT_DIR / "result.mp3")

    audio_file = await asyncio.get_event_loop().run_in_executor(
        None, text_to_speech, narration, audio_path
    )

    total_time = time.perf_counter() - t0
    logger.info("[orchestrator] Pipeline termine en %.2fs | audio : %s", total_time, audio_file)

    return {
        "scene":        scene,
        "narration":    narration,
        "audio_path":   audio_file,
        "duration_sec": round(total_time, 3),
    }


# ── Placeholder pour extension future (navigation) ───────────────────────────

async def run_navigation_module(scene: dict[str, Any]) -> dict[str, Any]:
    """
    [PLACEHOLDER] Module de navigation future.
    Analysera les obstacles et generera des instructions de deplacement.
    TODO: implementer guidance_service.py
    """
    logger.debug("[orchestrator] Module navigation non encore implemente.")
    return {"guidance": None, "status": "not_implemented"}


# ── Entree principale ────────────────────────────────────────────────────────

def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Visual Assistant -- Assistance visuelle malvoyants")
    parser.add_argument(
        "--image",
        type=str,
        default=str(DEFAULT_IMAGE),
        help=f"Chemin vers l'image a analyser (defaut : {DEFAULT_IMAGE})",
    )
    args = parser.parse_args()

    result = asyncio.run(run_pipeline(args.image))

    print("\n" + "=" * 60)
    print("NARRATION GENEREE")
    print("=" * 60)
    print(result["narration"])
    print("=" * 60)
    print(f"Audio : {result['audio_path']}")
    print(f"Duree totale : {result['duration_sec']}s")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()