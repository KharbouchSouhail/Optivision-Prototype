"""
ai_modules — Modules de vision par ordinateur pour l'assistance visuelle.
Chaque module est indépendant et peut être étendu sans modifier les autres.
"""

from .detector import detect_objects
from .recognizer import recognize_faces
from .reader import read_text

__all__ = ["detect_objects", "recognize_faces", "read_text"]