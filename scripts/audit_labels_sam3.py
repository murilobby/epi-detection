"""Lista anotações suspeitas do SH17 usando o SAM 3 sem treino como segunda opinião.

Duas listas por classe, para revisão visual (nada é corrigido automaticamente):
- anotação sem confirmação: nenhuma detecção do SAM 3 da mesma classe, com confiança mínima
  `--min-conf`, cobre a caixa com IoU >= `--iou`. Ex.: botas anotadas como colete;
- objeto sem anotação: detecção do SAM 3 com confiança >= `--high-conf` que não cobre nenhuma
  anotação da mesma classe com IoU >= `--iou`. Ex.: capacete real sem rótulo.
Ficam fora da segunda lista as detecções que cobrem, com IoU >= `--iou`, uma anotação original do
SH17 de uma classe vizinha (`OTHER_CLASSES`): máscara de solda é `face-guard`, não capacete, e
jaqueta refletiva é `safety-suit`, não colete. Só entram imagens que o SAM 3 já processou
(`timing.csv`), para uma rodada parcial não virar uma lista de falsas anotações sem confirmação.
Os painéis ficam em `runs/` (não versionado), porque mostram pessoas identificáveis.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from epi.data.convert import CLASSES
from epi.data.sh17 import read_voc
from epi.eval.matching import iou_matrix

TILE = 200
OTHER_CLASSES = {"helmet": {"face-guard"}, "safety-vest": {"safety-suit", "medical-suit"}}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="val")
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/sh17_epi"))
    parser.add_argument("--raw", type=Path, default=Path("data/raw/sh17"))
    parser.add_argument("--predictions", type=Path, default=Path("runs/sam3/zero_shot"))
    parser.add_argument("--choices", type=Path, default=Path("reports/compare/choices_from_val.json"))
    parser.add_argument("--classes", nargs="+", default=["helmet", "safety-vest"])
    parser.add_argument("--min-conf", type=float, default=0.1)
    parser.add_argument("--high-conf", type=float, default=0.7)
    parser.add_argument("--iou", type=float, default=0.3)
    parser.add_argument("--out", type=Path, default=Path("runs/sam3/audit"))
    return parser.parse_args()


def load_gt(dataset: Path, stem: str) -> tuple[np.ndarray, np.ndarray]:
    label = dataset / "labels" / f"{stem}.txt"
    values = np.loadtxt(label, ndmin=2) if label.stat().st_size else np.zeros((0, 5))
    cx, cy, w, h = values[:, 1:].T
    return values[:, 0].astype(int), np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)


def load_other_classes(raw: Path, stem: str, names: set[str]) -> np.ndarray:
    width, height, boxes = read_voc(raw / "voc_labels" / f"{stem}.xml")
    chosen = [[b.xmin / width, b.ymin / height, b.xmax / width, b.ymax / height] for b in boxes if b.name in names]
    return np.array(chosen, dtype=float).reshape(-1, 4)


def audit(args: argparse.Namespace) -> pd.DataFrame:
    prompts = json.loads(args.choices.read_text(encoding="utf-8"))["prompts"]
    preds = pd.read_csv(args.predictions / args.split / "predictions.csv")
    preds = preds[[prompts.get(c) == p for c, p in zip(preds.class_name, preds.prompt)]]
    by_stem = dict(tuple(preds.groupby("stem")))
    processed = set(pd.read_csv(args.predictions / args.split / "timing.csv").stem)
    stems = [Path(line).stem for line in (args.dataset / f"{args.split}.txt").read_text().split()]
    rows, skipped = [], 0
    for stem in (s for s in stems if s in processed):
        gt_cls, gt_xyxy = load_gt(args.dataset, stem)
        image_preds = by_stem.get(stem, preds.iloc[:0])
        for class_name in args.classes:
            gt = gt_xyxy[gt_cls == CLASSES.index(class_name)]
            mine = image_preds[image_preds.class_name == class_name]
            boxes = mine[["x0", "y0", "x1", "y1"]].to_numpy(dtype=float)
            iou = iou_matrix(gt, boxes) if len(gt) and len(boxes) else np.zeros((len(gt), len(boxes)))
            confident = (mine.conf >= args.min_conf).to_numpy()
            other = load_other_classes(args.raw, stem, OTHER_CLASSES.get(class_name, set()))
            other_iou = iou_matrix(other, boxes) if len(other) and len(boxes) else np.zeros((len(other), len(boxes)))
            for j, box in enumerate(gt):
                best = float(iou[j, confident].max(initial=0.0))
                if best < args.iou:
                    rows.append({"stem": stem, "class_name": class_name, "kind": "anotação sem confirmação",
                                 "conf": None, "best_iou": best, **dict(zip(["x0", "y0", "x1", "y1"], box))})
            for i, (_, det) in enumerate(mine.iterrows()):
                best = float(iou[:, i].max(initial=0.0))
                if det.conf >= args.high_conf and best < args.iou:
                    if other_iou[:, i].max(initial=0.0) >= args.iou:
                        skipped += 1
                        continue
                    rows.append({"stem": stem, "class_name": class_name, "kind": "objeto sem anotação",
                                 "conf": float(det.conf), "best_iou": best,
                                 **{k: float(det[k]) for k in ["x0", "y0", "x1", "y1"]}})
    print(f"{len(processed & set(stems))} de {len(stems)} imagens processadas; "
          f"{skipped} detecções descartadas por cobrirem {sorted(set().union(*OTHER_CLASSES.values()))}")
    columns = ["stem", "class_name", "kind", "conf", "best_iou", "x0", "y0", "x1", "y1"]
    return pd.DataFrame(rows, columns=columns)


def tile(dataset: Path, row: pd.Series, number: int) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(dataset / "images" / f"{row.stem}.jpg", dtype=np.uint8), cv2.IMREAD_COLOR)
    h, w = image.shape[:2]
    box = np.array([row.x0 * w, row.y0 * h, row.x1 * w, row.y1 * h])
    cv2.rectangle(image, tuple(box[:2].round().astype(int)), tuple(box[2:].round().astype(int)), (0, 0, 255), 2)
    margin = max(0.6 * max(box[2] - box[0], box[3] - box[1]), 40)
    x0, y0 = int(max(box[0] - margin, 0)), int(max(box[1] - margin, 0))
    x1, y1 = int(min(box[2] + margin, w)), int(min(box[3] + margin, h))
    crop = image[y0:y1, x0:x1]
    scale = TILE / max(crop.shape[:2])
    crop = cv2.resize(crop, (max(1, round(crop.shape[1] * scale)), max(1, round(crop.shape[0] * scale))))
    canvas = np.full((TILE, TILE, 3), 40, dtype=np.uint8)
    canvas[: crop.shape[0], : crop.shape[1]] = crop
    cv2.putText(canvas, str(number), (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(canvas, str(number), (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    table = audit(args)
    table.to_csv(args.out / f"{args.split}_candidates.csv", index=False, lineterminator="\n", float_format="%.4f")
    print(table.groupby(["class_name", "kind"]).size().to_string())
    for (class_name, kind), group in table.groupby(["class_name", "kind"]):
        group = group.sort_values("conf", ascending=False, na_position="last").head(40).reset_index(drop=True)
        group.index += 1
        tiles = [tile(args.dataset, row, number) for number, row in group.iterrows()]
        tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 8)
        board = np.vstack([np.hstack(tiles[i: i + 8]) for i in range(0, len(tiles), 8)])
        name = f"{args.split}_{class_name}_{'sem_confirmacao' if 'confirm' in kind else 'sem_anotacao'}"
        cv2.imencode(".jpg", board, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(args.out / f"{name}.jpg")
        group.rename_axis("tile").to_csv(args.out / f"{name}.csv", lineterminator="\n", float_format="%.4f")


if __name__ == "__main__":
    main()
