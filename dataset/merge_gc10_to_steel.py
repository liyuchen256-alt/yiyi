"""Merge GC10-DET into steel_merged training set."""
import os, glob, shutil, xml.etree.ElementTree as ET

DEST = r"d:\AI-All\LiBatteryDefectDetect\dataset\steel_merged"
GC10 = os.path.join(os.path.expanduser("~"), ".cache", "kagglehub", "datasets", "alex000kim", "gc10det", "versions", "1")

# Map GC10 10-class → Steel 6-class (approximate visual similarity)
CLASS_MAP = {
    "1_chongkong": 3, "2_hanfeng": 4, "3_yueyawan": 4,
    "4_shuiban": 2, "5_youban": 2, "6_siban": 2,
    "7_yiwu": 1, "8_yahen": 3, "9_zhehen": 5, "10_yaozhe": 4, "10_yaozhed": 4,
}

xml_dir = os.path.join(GC10, "lable")
added = 0
for xml_path in glob.glob(os.path.join(xml_dir, "*.xml")):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    size = root.find("size")
    w, h = int(size.find("width").text), int(size.find("height").text)

    yolo_lines = []
    for obj in root.findall("object"):
        gc_cls = obj.find("name").text.strip()
        if gc_cls not in CLASS_MAP:
            continue
        our_cls = CLASS_MAP[gc_cls]
        bbox = obj.find("bndbox")
        x1, y1 = int(bbox.find("xmin").text), int(bbox.find("ymin").text)
        x2, y2 = int(bbox.find("xmax").text), int(bbox.find("ymax").text)
        cx, cy = ((x1 + x2) / 2) / w, ((y1 + y2) / 2) / h
        bw, bh = (x2 - x1) / w, (y2 - y1) / h
        yolo_lines.append(f"{our_cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

    if not yolo_lines:
        continue

    img_name = os.path.splitext(os.path.basename(xml_path))[0] + ".jpg"
    img_src = None
    for sub in [str(i) for i in range(1, 11)]:
        candidate = os.path.join(GC10, sub, img_name)
        if os.path.exists(candidate):
            img_src = candidate
            break
    if not img_src:
        continue

    dst_name = f"gc10_{img_name}"
    dst_img = os.path.join(DEST, "train", "images", dst_name)
    shutil.copy2(img_src, dst_img)
    label_path = os.path.join(DEST, "train", "labels", dst_name.replace(".jpg", ".txt"))
    with open(label_path, "w") as f:
        f.write("\n".join(yolo_lines))
    added += 1

print(f"GC10-DET → steel_merged: {added} images")

# Count final distribution
from collections import Counter
per_class = Counter()
for split in ["train", "val", "test"]:
    for f in glob.glob(os.path.join(DEST, split, "labels", "*.txt")):
        with open(f) as fh:
            for l in fh:
                per_class[int(l.strip().split()[0])] += 1

NAMES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled_in_scale", "scratches"]
print("\nFinal class distribution:")
for cls_id in sorted(per_class.keys()):
    print(f"  {NAMES[cls_id]}: {per_class[cls_id]}")
print(f"  total: {sum(per_class.values())} bboxes")

for split in ["train", "val", "test"]:
    n = len(glob.glob(os.path.join(DEST, split, "images", "*.jpg")))
    print(f"{split}: {n} images")
