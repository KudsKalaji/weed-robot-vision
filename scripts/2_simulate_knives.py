from pathlib import Path
import cv2
from ultralytics import YOLO

# 1. Load your trained model
MODEL_PATH = "weights/best.pt"
TEST_DIR = Path("datasets/test_samples")
OUT_DIR = Path("runs/knife_sim")
OUT_DIR.mkdir(parents=True, exist_ok=True)

model = YOLO(MODEL_PATH)

# 2. Safety & Knife Settings
CROP_CONF = 0.25       # Lower threshold so we rarely miss a crop!
WEED_CONF = 0.30       # Higher threshold so we only cut real weeds
BUBBLE_PAD_PX = 35     # Extra safety margin (pixels) around every Crop

def boxes_overlap(box_a, box_b):
    """Returns True if two [x1, y1, x2, y2] boxes touch or overlap."""
    return not (
        box_a[2] < box_b[0] or
        box_a[0] > box_b[2] or
        box_a[3] < box_b[1] or
        box_a[1] > box_b[3]
    )

for img_path in sorted(TEST_DIR.glob("*.jpg")):
    img = cv2.imread(str(img_path))
    h, w, _ = img.shape
    mid_x = w // 2  # Center line dividing Left Knife vs. Right Knife

    # Run AI prediction (use low conf=0.25, then filter by class below)
    results = model.predict(img, conf=CROP_CONF, verbose=False)[0]

    crop_bubbles = []
    weeds = []

    for box in results.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        if cls_id == 0:  # Class 0 = Crop
            # Expand box to create the "Do Not Touch" Safety Bubble
            sx1 = max(0, x1 - BUBBLE_PAD_PX)
            sy1 = max(0, y1 - BUBBLE_PAD_PX)
            sx2 = min(w, x2 + BUBBLE_PAD_PX)
            sy2 = min(h, y2 + BUBBLE_PAD_PX)
            crop_bubbles.append((sx1, sy1, sx2, sy2))

            # Draw actual crop (solid blue) + safety bubble (dashed/outer cyan)
            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.rectangle(img, (sx1, sy1), (sx2, sy2), (255, 255, 0), 2)
            cv2.putText(img, f"CROP SAFE {conf:.2f}", (sx1, max(20, sy1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)

        elif cls_id == 1 and conf >= WEED_CONF:  # Class 1 = Weed
            weeds.append((x1, y1, x2, y2, conf))

    left_knife_cut = False
    right_knife_cut = False

    # Check every detected weed against all Crop Safety Bubbles
    for (wx1, wy1, wx2, wy2, conf) in weeds:
        in_danger_zone = any(boxes_overlap((wx1, wy1, wx2, wy2), cb) for cb in crop_bubbles)
        weed_center_x = (wx1 + wx2) // 2

        if in_danger_zone:
            # Red box = Too close to a crop, DO NOT CUT!
            cv2.rectangle(img, (wx1, wy1), (wx2, wy2), (0, 0, 255), 2)
            cv2.putText(img, "SKIP (NEAR CROP)", (wx1, max(20, wy1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        else:
            # Green box = Safe to cut! Check if it's on Left or Right side
            cv2.rectangle(img, (wx1, wy1), (wx2, wy2), (0, 255, 0), 2)
            if weed_center_x < mid_x:
                left_knife_cut = True
                side_label = "CUT LEFT"
            else:
                right_knife_cut = True
                side_label = "CUT RIGHT"
            cv2.putText(img, side_label, (wx1, max(20, wy1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # Draw center divider & knife status banner at top
    cv2.line(img, (mid_x, 0), (mid_x, h), (200, 200, 200), 1)
    status_text = (
        f"LEFT KNIFE: {'CUT!' if left_knife_cut else 'OFF'}   |   "
        f"RIGHT KNIFE: {'CUT!' if right_knife_cut else 'OFF'}"
    )
    cv2.rectangle(img, (0, 0), (w, 40), (0, 0, 0), -1)
    cv2.putText(img, status_text, (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    cv2.imwrite(str(OUT_DIR / img_path.name), img)
    print(f"{img_path.name} -> {status_text}")

print(f"\nDone! Open '{OUT_DIR}' to inspect your simulated knife decisions.")
