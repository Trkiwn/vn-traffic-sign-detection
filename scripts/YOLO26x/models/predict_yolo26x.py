"""Export single-image YOLO26x detections in original-pixel xyxy coordinates."""
import json
from model_yolo26x import PROJECT, image_args, predict_image

if __name__ == "__main__":
    args = image_args(__doc__)
    image, detections = predict_image(args)
    out = args.output or PROJECT / "outputs/predictions/yolo26x" / (args.image.stem + ".json")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as f:
        json.dump(dict(image=args.image.name, width=image.width, height=image.height,
                       threshold=args.threshold, detections=detections), f, indent=2)
    print(out)
