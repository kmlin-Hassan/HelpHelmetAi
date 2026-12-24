import glob
import io
import os
import time
import urllib.request
from typing import List, Optional

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

app = FastAPI(title="MotoHelmet AI 2-Stage Pro API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_PATH = os.environ.get("MODEL_PATH", "best.onnx")
if not os.path.exists(MODEL_PATH):
    found = [p for p in sorted(glob.glob("*.onnx")) if "yolov8" not in p.lower() and "stage1" not in p.lower()]
    if found:
        MODEL_PATH = found[0]

STAGE1_PATH = os.environ.get("STAGE1_MODEL_PATH", "yolov8n.onnx")
AUTO_DL_STAGE1 = os.environ.get("AUTO_DOWNLOAD_STAGE1", "1") == "1"

if not os.path.exists(STAGE1_PATH) and AUTO_DL_STAGE1:
    try:
        url = "https://huggingface.co/Kalray/yolov8/resolve/main/yolov8n.onnx"
        urllib.request.urlretrieve(url, STAGE1_PATH)
    except Exception:
        pass


def create_session(path: str):
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = int(os.environ.get("ORT_THREADS", "2"))
    opts.inter_op_num_threads = 1
    opts.enable_mem_pattern = True
    return ort.InferenceSession(path, sess_options=opts, providers=["CPUExecutionProvider"])


session = None
input_name = None
output_name = None
INPUT_SIZE = int(os.environ.get("INPUT_SIZE", "640"))

if os.path.exists(MODEL_PATH):
    session = create_session(MODEL_PATH)
    inp0 = session.get_inputs()[0]
    input_name = inp0.name
    output_name = session.get_outputs()[0].name
    if len(inp0.shape) >= 4 and isinstance(inp0.shape[2], int) and inp0.shape[2] >= 160:
        INPUT_SIZE = int(inp0.shape[2])

stage1_session = None
stage1_in = None
stage1_out = None
if os.path.exists(STAGE1_PATH):
    try:
        stage1_session = create_session(STAGE1_PATH)
        stage1_in = stage1_session.get_inputs()[0].name
        stage1_out = stage1_session.get_outputs()[0].name
    except Exception:
        stage1_session = None


def classify_label(label: str) -> str:
    s = label.strip().lower().replace("_", " ").replace("-", " ")
    if any(k in s for k in ["without", "no helmet", "nohelmet", "non helmet", "bare", "head"]):
        return "no_helmet"
    if "helmet" in s:
        return "helmet"
    return "other"


def nms(boxes: List[dict], iou_thresh: float, class_agnostic: bool = False) -> List[dict]:
    boxes = sorted(boxes, key=lambda b: b["score"], reverse=True)
    kept = []
    while boxes:
        best = boxes.pop(0)
        kept.append(best)
        rem = []
        for b in boxes:
            if not class_agnostic and b.get("classId") != best.get("classId"):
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


def filter_bad_shapes(boxes: List[dict]) -> List[dict]:
    out = []
    for b in boxes:
        if b["w"] < 6 or b["h"] < 6:
            continue
        ratio = b["w"] / max(b["h"], 1e-6)
        if ratio > 1.85 or ratio < 0.42:
            continue
        out.append(b)
    return out


def detect_stage1_riders(img: Image.Image) -> List[dict]:
    src_w, src_h = img.size
    sz = 640
    scale = min(sz / src_w, sz / src_h)
    nw, nh = int(round(src_w * scale)), int(round(src_h * scale))
    pad_x, pad_y = (sz - nw) // 2, (sz - nh) // 2
    canvas = Image.new("RGB", (sz, sz), (114, 114, 114))
    canvas.paste(img.resize((nw, nh), Image.Resampling.BILINEAR), (pad_x, pad_y))
    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    tensor = np.transpose(arr, (2, 0, 1))[None, ...]

    preds = stage1_session.run([stage1_out], {stage1_in: tensor})[0][0]
    if preds.shape[0] < preds.shape[1]:
        preds = preds.T

    def extract_cls(col_idx: int, thres: float) -> List[dict]:
        sc = preds[:, 4 + col_idx]
        keep = sc >= thres
        res = []
        for box, s in zip(preds[keep, :4], sc[keep]):
            cx, cy, bw, bh = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            x = max(0.0, (cx - bw / 2.0 - pad_x) / scale)
            y = max(0.0, (cy - bh / 2.0 - pad_y) / scale)
            w = max(0.0, min(src_w - x, bw / scale))
            h = max(0.0, min(src_h - y, bh / scale))
            res.append({"x": x, "y": y, "w": w, "h": h, "score": float(s), "classId": col_idx})
        return nms(res, 0.45)

    persons = extract_cls(0, 0.28)
    motos = extract_cls(3, 0.25)

    riders = []
    for m in motos:
        if m["w"] < 20 or m["h"] < 20:
            continue
        ux1, uy1, ux2, uy2 = m["x"], m["y"], m["x"] + m["w"], m["y"] + m["h"]
        has_p = False
        for p in persons:
            px1, py1, px2, py2 = p["x"], p["y"], p["x"] + p["w"], p["y"] + p["h"]
            ov_x = max(0.0, min(ux2, px2) - max(ux1, px1))
            if (ov_x / max(1.0, min(m["w"], p["w"])) > 0.22) and (py2 >= m["y"] - 0.25 * m["h"]) and (py1 <= m["y"] + m["h"]):
                ux1, uy1 = min(ux1, px1), min(uy1, py1)
                ux2, uy2 = max(ux2, px2), max(uy2, py2)
                has_p = True
        if not has_p:
            uy1 = max(0.0, m["y"] - 0.55 * m["h"])
        uy1 = max(0.0, uy1 - 0.08 * (uy2 - uy1))
        riders.append({
            "x": max(0.0, ux1),
            "y": max(0.0, uy1),
            "w": min(src_w - max(0.0, ux1), ux2 - max(0.0, ux1)),
            "h": min(src_h - max(0.0, uy1), uy2 - max(0.0, uy1)),
            "score": m["score"],
            "classId": 0,
        })
    return nms(riders, 0.55, class_agnostic=True)


def run_stage2_tiled(img: Image.Image, riders: List[dict], conf: float, iou: float, class_names: List[str]) -> List[dict]:
    src_w, src_h = img.size
    cols, rows = 3, 2
    cell_w, cell_h = INPUT_SIZE // cols, INPUT_SIZE // rows
    results = []

    for start in range(0, len(riders), 6):
        chunk = riders[start : start + 6]
        canvas = Image.new("RGB", (INPUT_SIZE, INPUT_SIZE), (114, 114, 114))
        meta = []
        for idx, rb in enumerate(chunk):
            cx1 = max(0, int(rb["x"] - 0.10 * rb["w"]))
            cy1 = max(0, int(rb["y"] - 0.08 * rb["h"]))
            cx2 = min(src_w, int(rb["x"] + rb["w"] * 1.10))
            cy2 = min(src_h, int(rb["y"] + rb["h"] * 0.62))
            cw, ch = cx2 - cx1, cy2 - cy1
            if cw < 16 or ch < 16:
                meta.append(None)
                continue
            r = min(cell_w / cw, cell_h / ch)
            nw, nh = max(1, int(round(cw * r))), max(1, int(round(ch * r)))
            ox = (idx % cols) * cell_w + (cell_w - nw) // 2
            oy = (idx // cols) * cell_h + (cell_h - nh) // 2
            crop = img.crop((cx1, cy1, cx2, cy2)).resize((nw, nh), Image.Resampling.BILINEAR)
            canvas.paste(crop, (ox, oy))
            meta.append((rb, ox, oy, nw, nh, r, cx1, cy1))

        arr = np.asarray(canvas, dtype=np.float32) / 255.0
        tensor = np.transpose(arr, (2, 0, 1))[None, ...]
        preds = session.run([output_name], {input_name: tensor})[0][0]
        if preds.shape[0] < preds.shape[1]:
            preds = preds.T

        scores = preds[:, 4:]
        cids = np.argmax(scores, axis=1)
        best_s = scores[np.arange(len(preds)), cids]
        keep = best_s >= conf

        tile_raw = []
        for box, cid, sc in zip(preds[keep, :4], cids[keep], best_s[keep]):
            cx, cy, bw, bh = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            tile_raw.append({
                "x": cx - bw / 2.0, "y": cy - bh / 2.0, "w": bw, "h": bh,
                "cx": cx, "cy": cy, "score": float(sc), "classId": int(cid),
            })
        tile_nms = nms(tile_raw, iou)

        for item in meta:
            if item is None:
                continue
            rb, ox, oy, nw, nh, r, cx1, cy1 = item
            for d in tile_nms:
                if ox <= d["cx"] <= ox + nw and oy <= d["cy"] <= oy + nh:
                    hx = max(0.0, cx1 + (max(d["x"], ox) - ox) / r)
                    hy = max(0.0, cy1 + (max(d["y"], oy) - oy) / r)
                    hw = max(0.0, min(src_w - hx, d["w"] / r))
                    hh = max(0.0, min(src_h - hy, d["h"] / r))
                    lbl = class_names[d["classId"]] if d["classId"] < len(class_names) else f"class_{d['classId']}"
                    results.append({
                        "x": hx, "y": hy, "w": hw, "h": hh,
                        "score": d["score"],
                        "classId": d["classId"],
                        "label": lbl,
                        "kind": classify_label(lbl),
                        "riderBox": {"x": rb["x"], "y": rb["y"], "w": rb["w"], "h": rb["h"]},
                    })

    return filter_bad_shapes(nms(results, iou))


@app.get("/")
@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": session is not None,
        "two_stage_ready": stage1_session is not None,
        "model": MODEL_PATH,
        "input_size": INPUT_SIZE,
    }


@app.post("/detect")
async def detect(
    file: UploadFile = File(...),
    conf: float = Query(0.35, ge=0.05, le=0.95),
    iou: float = Query(0.45, ge=0.10, le=0.95),
    classes: str = Query("helmet,no_helmet"),
    two_stage: int = Query(1),
):
    if session is None:
        return {"detections": [], "ms": 0, "error": "ไม่พบไฟล์โมเดล .onnx บนเซิร์ฟเวอร์"}

    t0 = time.perf_counter()
    raw_bytes = await file.read()
    img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    src_w, src_h = img.size
    class_names = [c.strip() for c in classes.split(",") if c.strip()]

    if two_stage == 1 and stage1_session is not None:
        riders = detect_stage1_riders(img)
        final_boxes = run_stage2_tiled(img, riders, conf, iou, class_names) if riders else []
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {"detections": final_boxes, "ms": ms, "width": src_w, "height": src_h, "mode": "2-stage-pro"}

    # Fallback 1-stage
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

    scores = preds[:, 4:]
    class_ids = np.argmax(scores, axis=1)
    best_scores = scores[np.arange(len(preds)), class_ids]

    keep = best_scores >= conf
    raw_boxes = []
    for box, cid, sc in zip(preds[keep, :4], class_ids[keep], best_scores[keep]):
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

    final_boxes = filter_bad_shapes(nms(raw_boxes, iou))
    ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {"detections": final_boxes, "ms": ms, "width": src_w, "height": src_h, "mode": "1-stage"}
