"""Lightweight local web interface for bronchoscopic image classification & Grad-CAM."""

from __future__ import annotations

import argparse
import base64
import io
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image

from src.config import load_config
from src.inference import BronchoscopyPredictor

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>BI2K-3 Bronchoscopy CNN Classifier</title>
  <style>
    :root { --bg: #0f172a; --card: #1e293b; --text: #f8fafc; --muted: #94a3b8; --accent: #38bdf8; }
    body { font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); margin: 0; padding: 2rem; }
    .container { max-width: 920px; margin: 0 auto; }
    h1 { margin-top: 0; font-size: 1.75rem; }
    .subtitle { color: var(--muted); margin-bottom: 1.5rem; }
    .card { background: var(--card); border-radius: 12px; padding: 1.5rem; margin-bottom: 1.5rem; border: 1px solid #334155; }
    .controls { display: flex; gap: 1rem; align-items: center; flex-wrap: wrap; }
    button { background: var(--accent); color: #0f172a; border: none; border-radius: 8px; padding: 0.65rem 1.25rem; font-weight: 600; cursor: pointer; }
    button:disabled { opacity: 0.5; cursor: not-allowed; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 1.25rem; }
    .preview img { width: 100%; border-radius: 8px; border: 1px solid #334155; background: #020617; }
    .bar-row { margin: 0.65rem 0; }
    .bar-label { display: flex; justify-content: space-between; font-size: 0.9rem; margin-bottom: 0.25rem; }
    .bar-track { background: #0f172a; height: 10px; border-radius: 999px; overflow: hidden; }
    .bar-fill { height: 100%; background: var(--accent); transition: width 0.25s ease; }
    .badge { display: inline-block; padding: 0.25rem 0.65rem; border-radius: 999px; font-weight: 600; background: #0284c7; color: white; }
    .note { color: var(--muted); font-size: 0.85rem; margin-top: 0.75rem; }
  </style>
</head>
<body>
  <div class="container">
    <h1>Bronchoscopic Image Classifier (BI2K-3)</h1>
    <p class="subtitle">Upload a white-light bronchoscopic image to classify Normal, Benign, or Malignant tissue with Grad-CAM explainability.</p>

    <div class="card">
      <div class="controls">
        <input type="file" id="fileInput" accept="image/*" />
        <button id="predictBtn" disabled>Analyze Image</button>
        <span id="statusText" class="subtitle" style="margin:0;"></span>
      </div>
      <p class="note">Research / educational decision-support prototype only — not a certified clinical diagnostic device.</p>
    </div>

    <div id="resultsCard" class="card" style="display:none;">
      <h2 style="margin-top:0;">Prediction: <span id="predBadge" class="badge"></span></h2>
      <div id="probBars"></div>
      <div class="grid" style="margin-top:1.25rem;">
        <div class="preview">
          <h3>Input Image</h3>
          <img id="origImg" alt="Original bronchoscopic frame" />
        </div>
        <div class="preview">
          <h3>Grad-CAM Attention Overlay</h3>
          <img id="camImg" alt="Grad-CAM heatmap overlay" />
        </div>
      </div>
    </div>
  </div>

  <script>
    const fileInput = document.getElementById("fileInput");
    const predictBtn = document.getElementById("predictBtn");
    const statusText = document.getElementById("statusText");
    const resultsCard = document.getElementById("resultsCard");
    const predBadge = document.getElementById("predBadge");
    const probBars = document.getElementById("probBars");
    const origImg = document.getElementById("origImg");
    const camImg = document.getElementById("camImg");
    let currentDataUrl = null;

    fileInput.addEventListener("change", () => {
      const file = fileInput.files[0];
      if (!file) { predictBtn.disabled = true; return; }
      const reader = new FileReader();
      reader.onload = () => {
        currentDataUrl = reader.result;
        origImg.src = currentDataUrl;
        predictBtn.disabled = false;
        statusText.textContent = file.name;
      };
      reader.readAsDataURL(file);
    });

    predictBtn.addEventListener("click", async () => {
      if (!currentDataUrl) return;
      predictBtn.disabled = true;
      statusText.textContent = "Running inference...";
      try {
        const resp = await fetch("/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ image: currentDataUrl })
        });
        const data = await resp.json();
        if (!resp.ok) throw new Error(data.error || "Prediction failed");
        predBadge.textContent = `${data.predicted_class} (${(data.confidence * 100).toFixed(1)}%)`;
        probBars.innerHTML = Object.entries(data.probabilities).map(([cls, p]) => `
          <div class="bar-row">
            <div class="bar-label"><span>${cls}</span><span>${(p * 100).toFixed(1)}%</span></div>
            <div class="bar-track"><div class="bar-fill" style="width:${(p * 100).toFixed(1)}%"></div></div>
          </div>
        `).join("");
        camImg.src = data.gradcam_data_url;
        resultsCard.style.display = "block";
        statusText.textContent = "Done.";
      } catch (err) {
        statusText.textContent = "Error: " + err.message;
      } finally {
        predictBtn.disabled = false;
      }
    });
  </script>
</body>
</html>
"""


def make_handler(predictor: BronchoscopyPredictor) -> type[BaseHTTPRequestHandler]:
    """Create HTTP request handler bound to a loaded BronchoscopyPredictor."""

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path not in ("/", "/index.html"):
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            body = HTML_PAGE.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            if self.path != "/predict":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                data = json.loads(raw.decode("utf-8"))
                img_b64 = data["image"].split(",", 1)[-1]
                img_bytes = base64.b64decode(img_b64)
                with Image.open(io.BytesIO(img_bytes)) as img:
                    res = predictor.predict_pil(img)

                overlay = res.pop("overlay_image")
                buf = io.BytesIO()
                overlay.save(buf, format="PNG")
                overlay_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                res["gradcam_data_url"] = f"data:image/png;base64,{overlay_b64}"
                self._send_json(res)
            except Exception as exc:  # noqa: BLE001
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

        def log_message(self, format: str, *args: object) -> None:
            return

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Start local bronchoscopy CNN web demo.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    cfg = load_config()
    ckpt_path = Path(args.checkpoint) if args.checkpoint else Path(cfg["output"]["checkpoint_path"])
    predictor = BronchoscopyPredictor(ckpt_path)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(predictor))
    print(f"Serving Bronchoscopy CNN UI at http://{args.host}:{args.port} (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        predictor.close()


if __name__ == "__main__":
    main()
