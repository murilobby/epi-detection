"""Monta painéis com uma amostra aleatória dos polígonos gerados, por classe, para a revisão visual.

Cada quadro mostra o recorte em volta da caixa anotada (branca) com o polígono gravado no rótulo
(preenchido). O número do quadro corresponde à linha do CSV da amostra, onde se anota a revisão.
Os painéis ficam em `runs/` (não versionado), porque mostram pessoas identificáveis.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from epi.data.convert import CLASSES

COLORS = {"person": (214, 120, 42), "head": (52, 104, 235), "helmet": (122, 175, 27), "safety-vest": (0, 161, 237)}
TILE = 200


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/sh17_epi"))
    parser.add_argument("--seg", type=Path, default=Path("data/processed/sh17_epi_seg"))
    parser.add_argument("--split", default="val")
    parser.add_argument("--per-class", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("runs/sam3/review"))
    return parser.parse_args()


def read_polygon(label: Path, instance: int, width: int, height: int) -> np.ndarray:
    values = label.read_text().splitlines()[instance].split()[1:]
    return (np.array(values, dtype=float).reshape(-1, 2) * [width, height]).round().astype(np.int32)


def tile(dataset: Path, seg: Path, row: pd.Series, number: int) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(seg / "images" / f"{row.stem}.jpg", dtype=np.uint8), cv2.IMREAD_COLOR)
    height, width = image.shape[:2]
    label_values = (dataset / "labels" / f"{row.stem}.txt").read_text().splitlines()[row.instance]
    cx, cy, w, h = (float(v) for v in label_values.split()[1:])
    box = np.array([(cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height])
    polygon = read_polygon(seg / "labels" / f"{row.stem}.txt", row.instance, width, height)

    overlay = image.copy()
    cv2.fillPoly(overlay, [polygon], COLORS[row.class_name])
    drawn = cv2.addWeighted(overlay, 0.45, image, 0.55, 0)
    cv2.polylines(drawn, [polygon], True, COLORS[row.class_name], 1, cv2.LINE_AA)
    cv2.rectangle(drawn, tuple(box[:2].round().astype(int)), tuple(box[2:].round().astype(int)), (255, 255, 255), 1)

    margin = max(0.25 * max(box[2] - box[0], box[3] - box[1]), 24)
    x0, y0 = int(max(box[0] - margin, 0)), int(max(box[1] - margin, 0))
    x1, y1 = int(min(box[2] + margin, width)), int(min(box[3] + margin, height))
    crop = drawn[y0:y1, x0:x1]
    scale = TILE / max(crop.shape[:2])
    crop = cv2.resize(crop, (max(1, round(crop.shape[1] * scale)), max(1, round(crop.shape[0] * scale))),
                      interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    canvas = np.full((TILE, TILE, 3), 40, dtype=np.uint8)
    canvas[: crop.shape[0], : crop.shape[1]] = crop
    cv2.putText(canvas, str(number), (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(canvas, str(number), (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def panel(tiles: list[np.ndarray], columns: int = 8) -> np.ndarray:
    rows = [np.hstack(tiles[i: i + columns] + [np.zeros_like(tiles[0])] * (columns - len(tiles[i: i + columns])))
            for i in range(0, len(tiles), columns)]
    return np.vstack(rows)


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    instances = pd.read_csv(args.seg / "instances.csv")
    instances = instances[instances.split == args.split]
    for class_name in CLASSES:
        rows = instances[instances.class_name == class_name]
        sample = rows.sample(min(args.per_class, len(rows)), random_state=args.seed).reset_index(drop=True)
        sample.index += 1
        image = panel([tile(args.dataset, args.seg, row, number) for number, row in sample.iterrows()])
        cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(
            args.out / f"{args.split}_{class_name}.jpg")
        sample.rename_axis("tile").to_csv(args.out / f"{args.split}_{class_name}.csv", lineterminator="\n")
        print(f"{class_name}: {len(sample)} quadros")


if __name__ == "__main__":
    main()
