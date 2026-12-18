import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

RAW_DIR = Path("datasets")
OUT_DIR = Path("datasets/processed")

CLASS_MAP = {
    "LYPES": 0,  # Crop (Tomato)
    "SOLNI": 1,  # Weed
    "POROL": 1,  # Weed
    "CYPRO": 1,  # Weed
    "SETVE": 1,  # Weed
    "ECHCG": 1,  # Weed
}


def convert_xml_to_yolo(xml_path, txt_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    size = root.find("size")
    img_w = float(size.find("width").text)
    img_h = float(size.find("height").text)

    yolo_lines = []
    for obj in root.findall("object"):
        name = obj.find("name").text.strip()
        if name not in CLASS_MAP:
            continue
        class_id = CLASS_MAP[name]
        bndbox = obj.find("bndbox")
        xmin = float(bndbox.find("xmin").text)
        ymin = float(bndbox.find("ymin").text)
        xmax = float(bndbox.find("xmax").text)
        ymax = float(bndbox.find("ymax").text)

        x_center = ((xmin + xmax) / 2.0) / img_w
        y_center = ((ymin + ymax) / 2.0) / img_h
        width = (xmax - xmin) / img_w
        height = (ymax - ymin) / img_h
        yolo_lines.append(
            f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"
        )

    with open(txt_path, "w") as f:
        f.write("\n".join(yolo_lines))


def main():
    for split in ["train", "val"]:
        (OUT_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    xml_files = [
        p for p in RAW_DIR.rglob("*.xml") if "processed" not in p.parts
    ]
    print(f"Found {len(xml_files)} XML files.")

    pairs = []
    for xml_path in xml_files:
        jpg_path = xml_path.with_suffix(".jpg")
        if not jpg_path.exists():
            jpg_path = xml_path.with_suffix(".JPG")
        if jpg_path.exists():
            pairs.append((jpg_path, xml_path))

    print(f"Matched {len(pairs)} image + XML pairs.")
    random.seed(42)
    random.shuffle(pairs)

    split_idx = int(len(pairs) * 0.8)
    splits = {"train": pairs[:split_idx], "val": pairs[split_idx:]}

    for split_name, items in splits.items():
        for jpg_path, xml_path in items:
            shutil.copy2(
                jpg_path, OUT_DIR / "images" / split_name / jpg_path.name
            )
            convert_xml_to_yolo(
                xml_path,
                OUT_DIR / "labels" / split_name / (jpg_path.stem + ".txt"),
            )

    print(
        f"Done! Train: {len(splits['train'])} | Val: {len(splits['val'])}"
    )


if __name__ == "__main__":
    main()
