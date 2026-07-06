import asyncio
import logging
import cv2
import numpy as np

logger = logging.getLogger(__name__)

DOCUMENT_TYPES = ["invoice", "contract", "id_card", "form", "receipt", "report", "letter", "unknown"]


class VisionEngine:
    """
    Document vision analysis:
    - Object detection via YOLOv8
    - Table detection via OpenCV contours
    - Signature / stamp detection via heuristics
    - Barcode / QR via pyzbar
    - Document classification via LLM vision (llama3.2-vision)
    """

    def __init__(self):
        self._yolo_model = None
        logger.info("VisionEngine initialized")

    def _get_yolo(self):
        if self._yolo_model is None:
            from ultralytics import YOLO
            self._yolo_model = YOLO("yolov8n.pt")
            logger.info("YOLOv8 loaded")
        return self._yolo_model

    async def detect(self, image_path: str) -> dict:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._detect_sync, image_path)

    def _detect_sync(self, image_path: str) -> dict:
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Cannot read image: {image_path}")

        objects = self._detect_objects(img, image_path)
        has_table = self._detect_table(img)
        has_signature = self._detect_signature(img)
        has_stamp = self._detect_stamp(img)
        has_barcode = self._detect_barcode(img)
        doc_type = self._estimate_document_type(img)
        quality = self._assess_quality(img)

        return {
            "objects": objects,
            "has_table": has_table,
            "has_signature": has_signature,
            "has_stamp": has_stamp,
            "has_barcode": has_barcode,
            "document_type": doc_type,
            "image_quality": quality,
        }

    def _detect_objects(self, img, image_path: str) -> list:
        try:
            model = self._get_yolo()
            results = model(image_path, verbose=False)
            objects = []
            for r in results:
                for box in r.boxes:
                    objects.append({
                        "label": model.names[int(box.cls)],
                        "confidence": round(float(box.conf), 3),
                        "bbox": [round(x, 1) for x in box.xyxy[0].tolist()],
                    })
            return objects
        except Exception as e:
            logger.warning(f"YOLO detection failed: {e}")
            return []

    def _detect_table(self, img) -> bool:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=100, minLineLength=100, maxLineGap=10)
        if lines is None:
            return False
        horizontal = sum(1 for l in lines if abs(l[0][1] - l[0][3]) < 5)
        vertical = sum(1 for l in lines if abs(l[0][0] - l[0][2]) < 5)
        return horizontal >= 3 and vertical >= 2

    def _detect_signature(self, img) -> bool:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        # Signature heuristic: irregular medium-size contour in lower portion
        h, w = img.shape[:2]
        lower_region = [c for c in contours if cv2.boundingRect(c)[1] > h * 0.6]
        for c in lower_region:
            area = cv2.contourArea(c)
            if 500 < area < 20000:
                x, y, cw, ch = cv2.boundingRect(c)
                aspect = cw / ch if ch > 0 else 0
                if 1.5 < aspect < 8:
                    return True
        return False

    def _detect_stamp(self, img) -> bool:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        # Red/blue stamp detection
        red_mask = cv2.inRange(hsv, (0, 100, 100), (10, 255, 255))
        blue_mask = cv2.inRange(hsv, (100, 100, 100), (130, 255, 255))
        combined = cv2.bitwise_or(red_mask, blue_mask)
        contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            area = cv2.contourArea(c)
            if area > 1000:
                perimeter = cv2.arcLength(c, True)
                circularity = 4 * np.pi * area / (perimeter ** 2) if perimeter > 0 else 0
                if circularity > 0.5:
                    return True
        return False

    def _detect_barcode(self, img) -> bool:
        try:
            from pyzbar.pyzbar import decode
            codes = decode(img)
            return len(codes) > 0
        except Exception:
            return False

    def _estimate_document_type(self, img) -> str:
        # Simple heuristic — LLM-based classification in classify()
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        aspect = w / h
        if aspect > 1.5:
            return "form"
        return "unknown"

    def _assess_quality(self, img) -> str:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        if laplacian_var > 500:
            return "high"
        elif laplacian_var > 100:
            return "medium"
        return "low"

    async def classify(self, image_path: str) -> dict:
        """Use llama3.2-vision via Ollama to classify document type."""
        import httpx, base64
        with open(image_path, "rb") as f:
            img_b64 = base64.b64encode(f.read()).decode()

        prompt = (
            "Classify this document. Reply with a JSON object with keys: "
            "type (invoice|contract|id_card|form|receipt|report|letter|other), "
            "language (es|en|other), confidence (0.0-1.0), notes (string)."
        )

        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.post(
                "http://ollama:11434/api/generate",
                json={
                    "model": "llama3.2-vision",
                    "prompt": prompt,
                    "images": [img_b64],
                    "stream": False,
                    "format": "json",
                },
            )
            data = response.json()
            import json
            return json.loads(data.get("response", "{}"))
