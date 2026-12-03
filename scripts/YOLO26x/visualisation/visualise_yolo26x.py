"""Draw selected-checkpoint detections on the original image and save a PNG."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models"))
from model_yolo26x import PROJECT, image_args, predict_image


def render(image, detections):
    from PIL import ImageDraw
    draw = ImageDraw.Draw(image)
    for r in detections:
        x, y, right, bottom = r["box"]
        draw.rectangle((x, y, right, bottom), outline="#ffbb33", width=3)
        draw.text((x + 2, max(0, y - 14)), f'{r["name"]} {r["score"]:.2f}',
                  fill="white", stroke_width=1, stroke_fill="black")
    return image


if __name__ == "__main__":
    args = image_args(__doc__)
    out = args.output or PROJECT / "outputs/predictions/yolo26x" / (args.image.stem + "_detected.png")
    if out.suffix.lower() != ".png":
        raise ValueError("--output must end in .png")
    image, detections = predict_image(args)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as f:
        render(image, detections).save(f, format="PNG")
    print(out)
