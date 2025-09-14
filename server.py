# server.py  — API-обёртка над YOLO + severity
# pip install fastapi uvicorn[standard] ultralytics opencv-python-headless python-multipart

from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from ultralytics import YOLO
import numpy as np, cv2, base64

# вверху рядом с импортами
import numpy as np
from typing import Any

def to_py(o: Any):
    """Рекурсивно конвертит numpy-скаляры/массивы в обычные python-типы."""
    if isinstance(o, np.generic):     # np.float32, np.int64, np.bool_ ...
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, dict):
        return {k: to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_py(v) for v in o]
    return o


# ==== НАСТРОЙ ПУТИ ====
WEIGHTS = r"C:\Yolo\CarClean\runs\detect\train4\weights\best.pt"
IMGSZ = 640
CONF = 0.25
DEVICE = 0  # или "cpu"

# ==== ИМЕНА КЛАССОВ В ТВОЕЙ МОДЕЛИ ====
DENT_NAME, SCRATCH_NAME, RUST_NAME = "dent", "scratch", "rust"

# ==== HEURISTIC (та же, что в predict_severity.py) ====
DENT_W, SCRATCH_W, RUST_W = 1.0, 0.8, 10.0
RUST_AREA_CLIP, ZOOM_MEAN_BOX_THR, ZOOM_PENALTY = 0.20, 0.15, 5.0

def severity_from_result(res, names):
    h, w = res.orig_shape[:2]; img_area = float(max(1, h*w))
    n_dent = n_scratch = 0; rust_area = 0.0; box_areas=[]
    boxes = getattr(res, "boxes", None)
    if boxes is not None and len(boxes):
        cls = boxes.cls.cpu().numpy().astype(int)
        xyxy = boxes.xyxy.cpu().numpy()
        for i, cid in enumerate(cls):
            label = names[cid] if isinstance(names, dict) else names[cid]
            x1,y1,x2,y2 = xyxy[i]
            area = max(0,(x2-x1))*max(0,(y2-y1)); box_areas.append(area)
            if label == DENT_NAME: n_dent += 1
            elif label == SCRATCH_NAME: n_scratch += 1
            elif label == RUST_NAME: rust_area += area
    rust_norm = min(rust_area/img_area, RUST_AREA_CLIP)
    mean_share = (sum(box_areas)/len(box_areas)/img_area) if box_areas else 0.0
    zoom = mean_share > ZOOM_MEAN_BOX_THR
    score = DENT_W*n_dent + SCRATCH_W*n_scratch + RUST_W*rust_norm
    if zoom: score = max(score - ZOOM_PENALTY*rust_norm, 0.0)
    sev = "none" if score<=0 else "light" if score<2 else "moderate" if score<4 else "severe"
    return sev, round(score,3), dict(
        dent=n_dent, scratch=n_scratch, rust_area_norm=round(rust_norm,4),
        mean_box_share=round(mean_share,4), zoom_flag=zoom
    )

# ==== FASTAPI ====
app = FastAPI(title="Car Condition API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"], allow_credentials=True
)

model = YOLO(WEIGHTS)  # грузим один раз

class PredictResponse(BaseModel):
    severity: str
    score: float
    details: dict
    boxes: list
    image_b64: str

@app.post("/predict", response_model=PredictResponse)
async def predict(file: UploadFile = File(...)):
    img_bytes = await file.read()
    img_np = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(img_np, cv2.IMREAD_COLOR)

    res = model.predict(img, imgsz=IMGSZ, conf=CONF, device=DEVICE, verbose=False)[0]
    sev, score, details = severity_from_result(res, model.names)

    boxes = []
    if res.boxes is not None and len(res.boxes):
        cls_ids = res.boxes.cls.cpu().numpy().astype(int)
        confs   = res.boxes.conf.cpu().numpy()
        xyxy    = res.boxes.xyxy.cpu().numpy()
        for (x1,y1,x2,y2), cid, cf in zip(xyxy, cls_ids, confs):
            label = model.names[cid] if isinstance(model.names, dict) else model.names[cid]
            boxes.append(dict(x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2), cls=label, conf=float(cf)))

    vis = res.plot()  # BGR
    _, buf = cv2.imencode(".png", vis)
    image_b64 = "data:image/png;base64," + base64.b64encode(buf).decode("utf-8")

    return PredictResponse(severity=sev, score=score, details=details, boxes=boxes, image_b64=image_b64)
