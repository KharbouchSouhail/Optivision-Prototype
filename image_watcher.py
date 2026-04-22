# image_watcher.py
"""
Surveille test_images/test_image.jpg.
Dès que l'image change → lance orchestrator.py automatiquement.
"""

import time
import logging
import subprocess
import sys
from pathlib import Path

IMAGE_PATH = Path(__file__).parent / "test_images" / "test_image.jpg"
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

def watch():
    last_mtime = None
    logging.info(f"Surveillance de {IMAGE_PATH} ...")

    while True:
        if IMAGE_PATH.exists():
            mtime = IMAGE_PATH.stat().st_mtime
            if mtime != last_mtime:
                last_mtime = mtime
                logging.info("Nouvelle image détectée → lancement de l'orchestrateur")
                subprocess.run([sys.executable, "orchestrator.py"])
        time.sleep(2)

if __name__ == "__main__":
    watch()