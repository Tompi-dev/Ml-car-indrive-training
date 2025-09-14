# from ultralytics import YOLO
# model =YOLO('yolov11_custom.pt')

# model.predict(source = "3567.jpg", 
#               show= True, 
#               save= True, 
#               conf =0.6, 
#               line_thickness=8, 
#               save_crop=True, 
#               save_txt=True)
# predict_severity.py (v2) — robust save + severity
# pip install ultralytics opencv-python-headless

from ultralytics import YOLO
from pathlib import Path
import argparse, csv, time, os
import cv2

# ---- edit if your trained class names differ ----
DENT_NAME = "dent"
SCRATCH_NAME = "scratch"
RUST_NAME = "rust"

# ---- heuristic weights & guards ----
DENT_W = 1.0
SCRATCH_W = 0.8
RUST_W = 10.0
RUST_AREA_CLIP = 0.20
ZOOM_MEAN_BOX_THR = 0.15
ZOOM_PENALTY = 5.0

def severity_from_result(res, names):
    h, w = res.orig_shape[:2]
    img_area = float(max(1, h * w))
    n_dent = n_scratch = 0
    rust_area_sum = 0.0
    box_areas = []

    boxes = getattr(res, "boxes", None)
    if boxes is not None and len(boxes):
        cls_ids = boxes.cls.cpu().numpy().astype(int)
        xyxy = boxes.xyxy.cpu().numpy()
        for i, cid in enumerate(cls_ids):
            label = names[cid] if isinstance(names, dict) else names[cid]
            x1, y1, x2, y2 = xyxy[i]
            area = max(0.0, (x2 - x1)) * max(0.0, (y2 - y1))
            box_areas.append(area)
            if label == DENT_NAME:
                n_dent += 1
            elif label == SCRATCH_NAME:
                n_scratch += 1
            elif label == RUST_NAME:
                rust_area_sum += area

    rust_area_norm = min(rust_area_sum / img_area, RUST_AREA_CLIP)
    mean_box_share = (sum(box_areas) / len(box_areas) / img_area) if box_areas else 0.0
    zoom_flag = mean_box_share > ZOOM_MEAN_BOX_THR

    score = DENT_W * n_dent + SCRATCH_W * n_scratch + RUST_W * rust_area_norm
    if zoom_flag:
        score = max(score - ZOOM_PENALTY * rust_area_norm, 0.0)

    if score <= 0: sev = "none"
    elif score < 2: sev = "light"
    elif score < 4: sev = "moderate"
    else: sev = "severe"

    return sev, round(score, 3), {
        "dent": n_dent,
        "scratch": n_scratch,
        "rust_area_norm": round(rust_area_norm, 4),
        "mean_box_share": round(mean_box_share, 4),
        "zoom_flag": zoom_flag
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="path to trained detector .pt")
    ap.add_argument("--source", required=True, help="image file or folder")
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default="0")  # or "cpu"
    ap.add_argument("--outdir", default="", help="custom output dir (optional)")
    args = ap.parse_args()

    # output dir
    stamp = time.strftime("%Y%m%d-%H%M%S")
    outdir = Path(args.outdir) if args.outdir else Path("runs") / "predict_severity" / stamp
    outdir.mkdir(parents=True, exist_ok=True)

    # load and run (we save ourselves)
    model = YOLO(args.model)
    results = model.predict(source=args.source, imgsz=args.imgsz, conf=args.conf,
                            device=args.device, save=False, verbose=False)
    names = model.names

    rows = []
    for res in results:
        in_path = Path(getattr(res, "path", "image.jpg"))
        sev, score, details = severity_from_result(res, names)
        print(f"{in_path.name}: SEVERITY={sev} (score={score}) details={details}")

        # save plotted image
        vis = res.plot()  # BGR
        cv2.imwrite(str(outdir / in_path.name), vis)

        rows.append([in_path.name, sev, score, details["dent"], details["scratch"],
                     details["rust_area_norm"], details["mean_box_share"], details["zoom_flag"]])

    # save csv
    csv_path = outdir / "severity_summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "severity", "score", "dent", "scratch", "rust_area_norm", "mean_box_share", "zoom_flag"])
        w.writerows(rows)

    print(f"\nSaved images to: {outdir}")
    print(f"Saved CSV: {csv_path}")

if __name__ == "__main__":
    main()
