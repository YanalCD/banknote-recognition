import json
import os
import shutil
import cv2

# --- PATHS ---
EBOWWA_DIR = "raw_data/ebowwa_coco"
HIREMATH_DIR = "raw_data/us_currency"
OUT_YOLO_DIR = "processed_data/yolo_dataset"
OUT_CROP_DIR = "processed_data/cropped_dataset"

SPLIT_MAP = {
    "train": "train",
    "valid": "val",
    "test": "test"
}

TARGET_CLASSES = {
    "1": 0,
    "5": 1,
    "10": 2,
    "20": 3,
    "50": 4,
    "100": 5
}

def map_ebowwa_category(cat_name):
    if "counterfeit" in cat_name.lower() or "fake" in cat_name.lower():
        return None
    denom = cat_name.upper().split("USD")[0].strip()
    return TARGET_CLASSES.get(denom, None)

def setup_dirs():
    for split in ["train", "val", "test"]:
        os.makedirs(f"{OUT_YOLO_DIR}/images/{split}", exist_ok=True)
        os.makedirs(f"{OUT_YOLO_DIR}/labels/{split}", exist_ok=True)
        for cls_id in range(6):
            os.makedirs(f"{OUT_CROP_DIR}/{split}/{cls_id}", exist_ok=True)

def process_ebowwa():
    for hf_split, yolo_split in SPLIT_MAP.items():
        split_dir = os.path.join(EBOWWA_DIR, hf_split)
        json_path = os.path.join(split_dir, "_annotations.coco.json")
        if not os.path.exists(json_path):
            print(f"Skipping {hf_split}: {json_path} not found.")
            continue

        with open(json_path, "r") as f:
            coco = json.load(f)

        cat_to_cls = {}
        for cat in coco["categories"]:
            mapped = map_ebowwa_category(cat["name"])
            if mapped is not None:
                cat_to_cls[cat["id"]] = mapped

        img_anns = {img["id"]: [] for img in coco["images"]}
        for ann in coco["annotations"]:
            if ann["category_id"] in cat_to_cls:
                img_anns[ann["image_id"]].append(ann)

        img_count, crop_count = 0, 0
        for img_info in coco["images"]:
            anns = img_anns[img_info["id"]]
            if not anns:
                continue

            fname = img_info["file_name"]
            src_img = os.path.join(split_dir, fname)
            img = cv2.imread(src_img)
            if img is None:
                continue

            h, w = img.shape[:2]
            shutil.copy(src_img, f"{OUT_YOLO_DIR}/images/{yolo_split}/{fname}")

            yolo_lines = []
            base_name = os.path.splitext(fname)[0]

            for idx, ann in enumerate(anns):
                cls_id = cat_to_cls[ann["category_id"]]
                x_min, y_min, bw, bh = ann["bbox"]

                xc = (x_min + bw / 2.0) / w
                yc = (y_min + bh / 2.0) / h
                wn = bw / w
                hn = bh / h
                yolo_lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")

                x1, y1 = max(0, int(x_min)), max(0, int(y_min))
                x2, y2 = min(w, int(x_min + bw)), min(h, int(y_min + bh))
                crop = img[y1:y2, x1:x2]
                if crop.size > 0:
                    cv2.imwrite(f"{OUT_CROP_DIR}/{yolo_split}/{cls_id}/{base_name}_c{idx}.jpg", crop)
                    crop_count += 1

            with open(f"{OUT_YOLO_DIR}/labels/{yolo_split}/{base_name}.txt", "w") as f:
                f.write("\n".join(yolo_lines))
            img_count += 1

        print(f"[{yolo_split.upper()}] Processed {img_count} scenes and {crop_count} bill crops from ebowwa.")

def merge_hiremath_into_train():
    folder_map = {
        "1 Dollar": 0,
        "5 Dollar": 1,
        "10 Dollar": 2,
        "50 Dollar": 4,
        "100 Dollar": 5
    }
    added = 0
    for folder_name, cls_id in folder_map.items():
        src_folder = os.path.join(HIREMATH_DIR, folder_name)
        if not os.path.exists(src_folder):
            print(f"Warning: Folder not found -> {src_folder}")
            continue
        for fname in os.listdir(src_folder):
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                src = os.path.join(src_folder, fname)
                dst = f"{OUT_CROP_DIR}/train/{cls_id}/hiremath_{fname}"
                shutil.copy(src, dst)
                added += 1
    print(f"[TRAIN] Added {added} extra single-bill crops from Hiremath dataset.")

if __name__ == "__main__":
    setup_dirs()
    process_ebowwa()
    merge_hiremath_into_train()
