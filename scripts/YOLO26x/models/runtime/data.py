"""Validate the pinned VNTS inputs and stage only train/validation square images."""

from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile
import numpy as np
from PIL import Image
from core import *

DEF = {"A": ([2297, 255, 639], None), "B": ([2201, 357, 633], GROUP_SHA)}


def coco_path(root, split):
    return root / "annotations" / f"instances_{split}.json"


def dhash(path):
    with Image.open(path) as im:
        im.draft("L", (128, 128))
        a = np.asarray(im.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    return int.from_bytes(np.packbits(a[:, 1:] > a[:, :-1]).tobytes(), "big")


def source_checkout(repo):
    require(
        git_sha(repo) == VGU, "Repository commit differs from the audited benchmark"
    )
    diff = subprocess.check_output(
        ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
        text=True,
    )
    require(not diff.strip(), "Pinned tracked project inputs differ from Git")
    return repo


def audit(repo, root, track, out):
    source_checkout(repo)
    cats = [
        x
        for x in (repo / "dataset/archive/classes_en.txt")
        .read_text(encoding="utf-8-sig")
        .splitlines()
        if x.strip()
    ]
    expected = [dict(id=i + 1, name=s) for i, s in enumerate(cats)]
    if track == "A":
        require(
            root.resolve() == (repo / "dataset/model_ready").resolve(),
            "Track A uses pinned Git historical input",
        )
    if track == "B":
        require(
            sha(root / "split_manifest.csv") == GROUP_SHA,
            "Track B group manifest hash mismatch",
        )
        v2 = repo / "research/scene_v2/verify.py"
        require(v2.is_file(), "Extract Scene V2 Release overlay into Git checkout")
        subprocess.run([__import__("sys").executable, str(v2), str(root)], check=True)
    groups = (
        {r["file_name"]: r["scene_id"] for r in rows(root / "split_manifest.csv")}
        if track == "B"
        else {}
    )
    manifest = []
    report = {}
    files_seen = set()
    hashes = defaultdict(set)
    scenes = defaultdict(set)
    vals = {}
    seen_coords = 0
    for split, n_expected in zip(SPLITS, DEF[track][0]):
        path = coco_path(root, split)
        d = load(path)
        ids = {i["id"]: i for i in d["images"]}
        objects = defaultdict(list)
        require(
            d["categories"] == expected and len(expected) == 52,
            "Unexpected 52-class mapping",
        )
        require(
            len(ids) == len(d["images"]) == n_expected
            and len({a["id"] for a in d["annotations"]}) == len(d["annotations"]),
            "Split count or IDs",
        )
        for a in d["annotations"]:
            require(
                a["image_id"] in ids and 1 <= a["category_id"] <= 52,
                "Annotation references unknown ID",
            )
            objects[a["image_id"]].append(a)
        names = {im["file_name"] for im in ids.values()}
        require(
            not (names & files_seen)
            and len(names) == len(ids)
            and names
            == {
                p.name
                for p in (root / "images" / split).iterdir()
                if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
            },
            "Image membership",
        )
        require(
            {Path(n).stem + ".txt" for n in names}
            == {p.name for p in (root / "labels" / split).glob("*.txt")},
            "Label membership",
        )
        files_seen.update(names)
        counts = Counter()
        for i, im in sorted(ids.items()):
            n = im["file_name"]
            require(Path(n).name == n, "Image filename must be a basename")
            image = root / "images" / split / n
            label = root / "labels" / split / Path(n).with_suffix(".txt")
            h = sha(image)
            hashes[h].add(split)
            vals[n] = dhash(image)
            w, h_px = im["width"], im["height"]
            with Image.open(image) as f:
                require(f.size == (w, h_px), "Invalid image dimensions")
                f.load()
            ll = label.read_text().splitlines()
            require(len(ll) == len(objects[i]), "YOLO/COCO object count")
            for a, line in zip(objects[i], ll):
                x, y, bw, bh = a["bbox"]
                c, cx, cy, ww, hh = map(float, line.split())
                counts[a["category_id"]] += 1
                require(
                    min(x, y) >= 0
                    and min(bw, bh) > 0
                    and x + bw <= w + 1e-6
                    and y + bh <= h_px + 1e-6
                    and abs(a["area"] - bw * bh) <= 1e-4,
                    "Bad native box",
                )
                require(
                    c == a["category_id"] - 1
                    and np.allclose(
                        [(cx - ww / 2) * w, (cy - hh / 2) * h_px, ww * w, hh * h_px],
                        a["bbox"],
                        rtol=0,
                        atol=1e-5,
                    ),
                    "Bad YOLO round trip",
                )
                seen_coords += 1
            if groups:
                scenes[groups[n]].add(split)
            manifest.append(
                dict(
                    split=split,
                    image_id=i,
                    file_name=n,
                    sha256=h,
                    label_sha256=sha(label),
                    scene_id=groups.get(n, ""),
                )
            )
        report[split] = dict(
            images=len(ids),
            boxes=len(d["annotations"]),
            annotation_sha256=sha(path),
            boxes_per_class={str(i): counts[i] for i in range(1, 53)},
        )
    require(seen_coords == 8334, "Bounding-box total differs")
    cross_same = sum(len(x) > 1 for x in hashes.values())
    cross_group = sum(len(x) > 1 for x in scenes.values())
    require(cross_same == 0 and cross_group == 0, "Exact or group crossing")
    encoded = {
        s: np.array(
            [vals[r["file_name"]] for r in manifest if r["split"] == s], np.uint64
        )
        for s in SPLITS
    }
    near = {}
    for threshold in (4, 6, 8, 10):
        counts = {}
        test_ids = set()
        for a, b in combinations(SPLITS, 2):
            n = 0
            for v in encoded[a]:
                idx = np.flatnonzero(np.bitwise_count(encoded[b] ^ v) <= threshold)
                n += len(idx)
                if b == "test":
                    test_ids.update(idx.tolist())
            counts[f"{a}_{b}"] = n
        near[str(threshold)] = dict(
            pairs=counts, test_images_with_train_or_validation=len(test_ids)
        )
    require(
        near["6"]["test_images_with_train_or_validation"]
        == (349 if track == "A" else 0),
        "Near-duplicate control differs",
    )
    from importlib import import_module
    import sys

    sys.path.insert(0, str(repo / "scripts/analysis"))
    fn = import_module("clean_test_and_bootstrap").clean_stems_from_pairs
    subsets = {}
    if track == "A":
        test = [r for r in manifest if r["split"] == "test"]
        sets = fn(
            repo / "scripts/analysis/near_duplicate_pairs.csv",
            {Path(r["file_name"]).stem for r in test},
            [4, 6],
        )
        subsets = {
            str(t): [
                r["image_id"] for r in test if Path(r["file_name"]).stem in sets[t]
            ]
            for t in (4, 6)
        }
        require(
            [len(subsets[str(t)]) for t in (4, 6)] == [407, 290],
            "Clean sensitivity subsets differ",
        )
    out.mkdir(exist_ok=True, parents=True)
    csv_write(out / "images.csv", manifest)
    write(out / "filtered_test_ids.json", subsets)
    result = dict(
        track=track,
        upstream_dataset="maitam/vietnamese-traffic-signs v8",
        archive_version=8,
        git_commit=VGU,
        splits=report,
        manifest_sha256=sha(out / "images.csv"),
        group_overlap=cross_group if groups else None,
        exact_overlap=cross_same,
        near_duplicates=near,
        coord_checks=seen_coords,
    )
    result["fingerprint"] = fingerprint(result)
    write(out / "dataset.json", result)
    return result


def rgb_square(path):
    with Image.open(path) as image:
        return image.convert("RGB").resize((640, 640), Image.Resampling.BICUBIC)


def stage(root, out, manifest, smoke=None):
    identity = dict(
        manifest_sha256=sha(manifest), smoke=smoke, resize=PROTOCOL["resize"]
    )
    if out.exists():
        require(load(out / "stage.json") == identity, "Staged cache mismatch")
        records = rows(out / "files.csv")
        require(
            all(
                sha(out / r["image"]) == r["image_sha256"]
                and sha(out / r["label"]) == r["label_sha256"]
                for r in records
            ),
            "Staged cache changed",
        )
        return out / "data.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        dst = Path(temp) / "stage"
        dst.mkdir()
        data = rows(manifest)
        records = []
        for split in ("train", "validation"):
            records_for_split = [r for r in data if r["split"] == split]
            if smoke:
                records_for_split = records_for_split[
                    : smoke[0 if split == "train" else 1]
                ]
            for folder in ("images", "labels"):
                (dst / folder / split).mkdir(parents=True)
            for row in records_for_split:
                name = Path(row["file_name"])
                im = root / "images" / split / name
                lab = root / "labels" / split / name.with_suffix(".txt")
                require(
                    sha(im) == row["sha256"] and sha(lab) == row["label_sha256"],
                    "Image or label changed after audit",
                )
                a = dst / "images" / split / name.with_suffix(".png")
                b = dst / "labels" / split / lab.name
                square = rgb_square(im)
                square.save(a, compress_level=1)
                shutil.copyfile(lab, b)
                with Image.open(a) as check:
                    require(
                        check.size == (640, 640)
                        and check.tobytes() == square.tobytes(),
                        "Square PNG pixels mismatch",
                    )
                records.append(
                    dict(
                        image=str(a.relative_to(dst)),
                        label=str(b.relative_to(dst)),
                        image_sha256=sha(a),
                        label_sha256=sha(b),
                    )
                )
        cats = load(coco_path(root, "train"))["categories"]
        write(
            dst / "data.yaml",
            dict(
                path=str(out.resolve()),
                train="images/train",
                val="images/validation",
                names=[r["name"] for r in cats],
            ),
        )
        csv_write(dst / "files.csv", records)
        write(dst / "stage.json", identity)
        dst.rename(out)
    return out / "data.yaml"
