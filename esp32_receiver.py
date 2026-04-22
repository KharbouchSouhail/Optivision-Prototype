# esp32_receiver.py
"""
Reçoit la photo de l'ESP32-CAM via HTTP POST,
la sauvegarde dans test_images/test_image.jpg (remplace l'ancienne).
"""

from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import logging

IMAGE_PATH = Path(__file__).parent / "test_images" / "test_image.jpg"
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

class CamHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        size = int(self.headers.get("Content-Length", 0))
        data = self.rfile.read(size)

        # Supprimer l'ancienne image puis sauvegarder la nouvelle
        if IMAGE_PATH.exists():
            IMAGE_PATH.unlink()
        IMAGE_PATH.write_bytes(data)

        logging.info(f"Nouvelle image reçue ({size} bytes)")
        self.send_response(200)
        self.end_headers()

    def log_message(self, *args): pass  # silence les logs HTTP bruts

if __name__ == "__main__":
    server = HTTPServer(("0.0.0.0", 8080), CamHandler)
    logging.info("En attente de l'ESP32 sur le port 8080...")
    server.serve_forever()