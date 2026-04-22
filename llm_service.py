"""
llm_service.py -- Generation de narration via Groq API (LLaMA 3.1 70B).
Transforme le JSON de scene en description audio pour personnes malvoyantes.
"""

import json
import logging
import os
from typing import Any

from dotenv import load_dotenv
from pathlib import Path
load_dotenv(dotenv_path=Path(__file__).parent / ".env", override=True)
api_key = os.getenv("GROQ_API_KEY", "")


logger = logging.getLogger(__name__)

# Modele Groq recommande (verifier disponibilite sur https://console.groq.com)
GROQ_MODEL = "llama-3.3-70b-versatile"  # plus performant que 3.1, meme prix et latence
MAX_TOKENS   = 120    # suffisant pour < 50 mots
TEMPERATURE  = 0.4    # peu creatif = descriptions stables et fiables


def _build_prompt(scene: dict[str, Any]) -> str:
    """
    Construit le prompt utilisateur a partir du JSON de scene.
    Formate les donnees de facon lisible pour le LLM.
    """
    objects = scene.get("objects", [])
    faces   = scene.get("faces",   [])
    texts   = scene.get("text",    [])

    obj_desc  = ", ".join(f"{o['label']} ({o['distance']})" for o in objects) or "aucun"
    face_desc = ", ".join(f"{f['name']}" for f in faces if f["name"] != "Unknown") or "aucun"
    text_desc = ", ".join(f['text'] for f in texts) or "aucun"

    return (
        f"Objets detectes : {obj_desc}\n"
        f"Personnes reconnues : {face_desc}\n"
        f"Textes visibles : {text_desc}\n\n"
        f"Genere une narration de moins de 50 mots pour une personne aveugle. "
        f"Decris d'abord les obstacles ou dangers proches, puis le contexte general. "
        f"Sois precis, naturel, et n'utilise pas de jargon technique."
    )


SYSTEM_PROMPT = """Tu es un assistant audio pour personnes malvoyantes.
Regles strictes :
- Reponse UNIQUEMENT en francais
- dans le cas un panorama avec plusieurs elements, decris d'abord les obstacles ou dangers proches, puis le contexte general
- si il ya un panaux qui conitient des text decrire un descreption generale du contenu avec quelque detaillies, mais ne pas lire le text mot par mot
- STRICTEMENT moins de 50 mots
- Commence par les obstacles ou elements proches (securite en premier)
- Langage naturel et fluide, comme une voix humaine bienveillante
- Aucun titre, aucune liste, aucune ponctuation complexe
- dans chaqun des conversation il doit statless n'a pas de relation entre les conversation, il doit juste decrire la scene actuelle
- Une seule phrase ou deux maximum"""


def generate_narration(scene: dict[str, Any]) -> str:
    """
    Envoie le JSON de scene a Groq et retourne la narration generee.

    Args:
        scene: Dict contenant les cles "objects", "faces", "text".

    Returns:
        Narration textuelle (str). Retourne un fallback si erreur.
    """
    try:
        from groq import Groq
    except ImportError as exc:
        logger.error("[llm_service] Import manquant : %s", exc)
        return "Impossible de generer une description. Verifiez votre environnement."

    api_key = os.getenv("GROQ_API_KEY", "")
    if not api_key:
        logger.error("[llm_service] GROQ_API_KEY absent dans l'environnement.")
        return "Cle API Groq manquante. Configurez le fichier .env."

    try:
        client = Groq(api_key=api_key)
        user_prompt = _build_prompt(scene)

        logger.debug("[llm_service] Prompt envoye :\n%s", user_prompt)

        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": user_prompt},
            ],
            max_tokens=MAX_TOKENS,
            temperature=TEMPERATURE,
        )

        narration = response.choices[0].message.content.strip()
        logger.info("[llm_service] Narration generee (%d mots)", len(narration.split()))
        return narration

    except Exception as exc:
        logger.exception("[llm_service] Erreur API Groq : %s", exc)
        return "Une erreur est survenue lors de la generation de la description."