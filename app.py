import glob
import io
import os
import time
from typing import List

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

app = FastAPI(title="MotoHelmet AI Inference API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_PATH = os.environ.get("MODEL_PATH", "best.onnx")
if not os.path.exists(MODEL_PATH):
    found = sorted(glob.glob("*.onnx"))
    if found:
        MODEL_PATH = found[0]
INPUT_SIZE = int(os.environ.get("INPUT_SIZE", "640"))

session = None
input_name = None
output_name = None

if os.path.exists(MODEL_PATH):
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.enable_mem_pattern = True
    session = ort.InferenceSession(MODEL_PATH, sess_options=opts, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name


def classify_label(label: str) -> str:
    s = label.strip().lower().replace("_", " ").replace("-", " ")
    if any(k in s for k in ["without", "no helmet", "nohelmet", "non helmet", "bare", "head"]):
        return "no_helmet"
    if "helmet" in s:
        return "helmet"
    return "other"


def nms(boxes: List[dict], iou_thresh: float) -> List[dict]:
    boxes = sorted(boxes, key=lambda b: b["score"], reverse=True)
    kept = []
    while boxes:
        best = boxes.pop(0)
        kept.append(best)
        rem = []
        for b in boxes:
            if b["classId"] != best["classId"]:
                rem.append(b)
                continue
            x1 = max(best["x"], b["x"])
            y1 = max(best["y"], b["y"])
            x2 = min(best["x"] + best["w"], b["x"] + b["w"])
            y2 = min(best["y"] + best["h"], b["y"] + b["h"])
            inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            union = best["w"] * best["h"] + b["w"] * b["h"] - inter
            if (inter / union if union > 0 else 0.0) <= iou_thresh:
                rem.append(b)
        boxes = rem
    return kept


@app.get("/")
@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": session is not None,
        "model": MODEL_PATH,
        "input_size": INPUT_SIZE,
    }


@app.post("/detect")
async def detect(
    file: UploadFile = File(...),
    conf: float = Query(0.50, ge=0.05, le=0.95),
    iou: float = Query(0.45, ge=0.10, le=0.95),
    classes: str = Query("helmet,no_helmet"),
):
    if session is None:
        return {"detections": [], "ms": 0, "error": "ไม่พบไฟล์โมเดล .onnx บนเซิร์ฟเวอร์"}

    t0 = time.perf_counter()
    raw_bytes = await file.read()
    img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    src_w, src_h = img.size

    scale = min(INPUT_SIZE / src_w, INPUT_SIZE / src_h)
    nw, nh = int(round(src_w * scale)), int(round(src_h * scale))
    pad_x, pad_y = (INPUT_SIZE - nw) // 2, (INPUT_SIZE - nh) // 2

    canvas = Image.new("RGB", (INPUT_SIZE, INPUT_SIZE), (114, 114, 114))
    canvas.paste(img.resize((nw, nh), Image.Resampling.BILINEAR), (pad_x, pad_y))

    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    tensor = np.transpose(arr, (2, 0, 1))[None, ...]

    out = session.run([output_name], {input_name: tensor})[0]
    preds = out[0]
    if preds.shape[0] < preds.shape[1]:
        preds = preds.T

    class_names = [c.strip() for c in classes.split(",") if c.strip()]
    scores = preds[:, 4:]
    class_ids = np.argmax(scores, axis=1)
    best_scores = scores[np.arange(len(preds)), class_ids]

    keep = best_scores >= conf
    preds = preds[keep]
    class_ids = class_ids[keep]
    best_scores = best_scores[keep]

    raw_boxes = []
    for box, cid, sc in zip(preds[:, :4], class_ids, best_scores):
        cx, cy, bw, bh = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        x = max(0.0, (cx - bw / 2.0 - pad_x) / scale)
        y = max(0.0, (cy - bh / 2.0 - pad_y) / scale)
        w = max(0.0, min(src_w - x, bw / scale))
        h = max(0.0, min(src_h - y, bh / scale))
        lbl = class_names[int(cid)] if int(cid) < len(class_names) else f"class_{int(cid)}"
        raw_boxes.append({
            "x": x, "y": y, "w": w, "h": h,
            "score": float(sc),
            "classId": int(cid),
            "label": lbl,
            "kind": classify_label(lbl),
        })

    final_boxes = nms(raw_boxes, iou)
    ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {"detections": final_boxes, "ms": ms, "width": src_w, "height": src_h}
