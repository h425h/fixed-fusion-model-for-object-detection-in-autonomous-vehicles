"""
Step 5: the actual overfit test - train YOLO11n on the tiny 200-image subset
with the augmentations that would fight memorization turned off, and check
that train loss and mAP converge to near-perfect on this same tiny set.

Uses the ultralytics Python API directly (not the `yolo` CLI command) so
this doesn't depend on where pip happened to put a console-script entry
point on your PATH - same class of issue as the cv2 import earlier.

See train_overfit_pytorch.py for a separate, independent overfit check
built on a hand-rolled PyTorch loop instead of YOLO.train().

Usage:
    python3 -m pip install ultralytics
    python3 train_overfit_ultralytics.py --data "/path/to/DSEC dataset/overfit_subset/data.yaml"
"""

import argparse

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data", required=True, help="Path to data.yaml from build_overfit_subset.py"
    )
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument(
        "--model",
        default="yolo11n.pt",
        help="Smallest YOLO11 checkpoint - auto-downloads on first run",
    )
    parser.add_argument("--name", default="overfit_check")
    args = parser.parse_args()

    model = YOLO(args.model)

    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        name=args.name,
        exist_ok=True,
        patience=0,  # never early-stop - we WANT it to keep grinding toward zero loss
        # augmentations that combine/perturb across images fight memorization
        # on a fixed 200-image set - turn them off so a failure to converge
        # means a labels problem, not "augmentation made it harder than it needs to be"
        mosaic=0.0,
        mixup=0.0,
        copy_paste=0.0,
        degrees=0.0,
        translate=0.0,
        scale=0.0,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.0,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.0,
    )

    print()
    print("Training done. What to check:")
    print(
        "  - box_loss and cls_loss in the last few epochs should be near zero, not plateaued high"
    )
    print(
        "  - mAP50 on this same 200-image set (val == train here, on purpose) should be near 1.0"
    )
    print("  - runs/detect/<name>/results.png plots the loss/mAP curves over training")
    print(
        "  - runs/detect/<name>/val_batch0_pred.jpg overlays the MODEL'S predicted boxes -"
    )
    print(
        "    a second, independent visual check on top of verify_overlays.py's ground-truth check"
    )
    print(
        "  - if loss plateaus high or mAP stays low, that's real evidence of a labels problem,"
    )
    print(
        "    not just 'needs more epochs' - a model with zero regularization pressure and only"
    )
    print(
        "    200 fixed images with no cross-image augmentation should be able to memorize them"
    )


if __name__ == "__main__":
    main()
