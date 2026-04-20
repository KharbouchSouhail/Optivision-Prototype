"""
tts_service.py -- Conversion texte -> audio MP3 via gTTS.
Sauvegarde dans output_audio/result.mp3 par defaut.
"""

import logging
from pathlib import Path

logger = logging.getLogger(__name__)

OUTPUT_DIR      = Path("output_audio")
DEFAULT_AUDIO   = OUTPUT_DIR / "result.mp3"
TTS_LANGUAGE    = "fr"   # langue de synthese vocale


def text_to_speech(text: str, output_path: str | None = None) -> str:
    """
    Convertit un texte en fichier audio MP3.

    Args:
        text:        Texte a synthetiser.
        output_path: Chemin de sauvegarde (defaut : output_audio/result.mp3).

    Returns:
        Chemin absolu du fichier MP3 genere, ou chaine vide si echec.
    """
    try:
        from gtts import gTTS
    except ImportError as exc:
        logger.error("[tts_service] Import manquant : %s", exc)
        return ""

    if not text or not text.strip():
        logger.warning("[tts_service] Texte vide -- aucun fichier audio genere.")
        return ""

    # Determination du chemin de sortie
    out_path = Path(output_path) if output_path else DEFAULT_AUDIO

    try:
        # Creation du dossier si absent
        out_path.parent.mkdir(parents=True, exist_ok=True)

        tts = gTTS(text=text.strip(), lang=TTS_LANGUAGE, slow=False)
        tts.save(str(out_path))

        logger.info("[tts_service] Audio sauvegarde : %s", out_path.resolve())
        return str(out_path.resolve())

    except Exception as exc:
        logger.exception("[tts_service] Erreur lors de la synthese : %s", exc)
        return ""