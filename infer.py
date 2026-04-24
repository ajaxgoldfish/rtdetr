import os
from pathlib import Path

import numpy as np
import supervision as sv
from PIL import Image
from rfdetr import RFDETRSegSmall

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
TEST_DIR = Path("./test_images")
OUTPUT_DIR = Path("./test_images/results")
CHECKPOINT = "./output/checkpoint_best_ema.pth"
THRESHOLD = 0.5

CLASS_NAMES = ["box"]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model = RFDETRSegSmall(pretrain_weights=CHECKPOINT)

    # num_select 不能超过 num_queries * num_classes，否则 topk 会越界
    num_queries = model.model.args.num_queries
    num_classes = model.model.args.num_classes + 1
    max_select = num_queries * num_classes
    if model.model.postprocess.num_select > max_select:
        model.model.postprocess.num_select = max_select

    image_paths = sorted(
        p for p in TEST_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    if not image_paths:
        print(f"未在 {TEST_DIR} 中找到任何图片，请先放入待测试的图片。")
        return

    mask_annotator = sv.MaskAnnotator(opacity=0.4)
    box_annotator = sv.BoxAnnotator(thickness=2)
    label_annotator = sv.LabelAnnotator(text_scale=0.5, text_thickness=1)

    print(f"共找到 {len(image_paths)} 张图片，开始推理...")

    for img_path in image_paths:
        image = Image.open(img_path).convert("RGB")
        detections = model.predict(image, threshold=THRESHOLD)

        labels = [
            f"{CLASS_NAMES[cid]} {conf:.2f}"
            for cid, conf in zip(detections.class_id, detections.confidence)
        ]

        annotated = np.array(image)
        annotated = mask_annotator.annotate(annotated, detections)
        annotated = box_annotator.annotate(annotated, detections)
        annotated = label_annotator.annotate(annotated, detections, labels)

        save_path = OUTPUT_DIR / f"{img_path.stem}_result{img_path.suffix}"
        Image.fromarray(annotated).save(save_path)

        print(f"  {img_path.name} -> 检测到 {len(detections)} 个目标 -> 已保存 {save_path.name}")

    print(f"\n推理完成！结果已保存到 {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
