"""Compara detectores com a mesma régua de mAP num conjunto, com intervalos de confiança por bootstrap.

Detectores aceitos: um ou mais pesos do YOLOv8s, cada um num tamanho de entrada (`--yolo
nome=pesos@tamanho`), e o SAM 3 sem treino, a partir das detecções de `scripts/zero_shot_sam3.py`.

- mAP: calculado por `epi.eval.ap`. Para o YOLOv8s, sobre as detecções do próprio `model.val`
  (confiança mínima 0,001 e várias classes por caixa), cujo mAP oficial também é gravado, para
  conferir que a régua reproduz o número do Ultralytics. As detecções do SAM 3 entram como saem
  do modelo, sem NMS.
- Segunda régua: a avaliação do COCO (`faster-coco-eval`), gravada junto para conferência.
- Intervalos de 95%: bootstrap de imagens, com os mesmos sorteios para todos os detectores; a
  diferença de cada detector para o primeiro da lista é pareada.
- Contagens num limiar (precisão, recall, F1 e recall por tamanho): para o YOLOv8s, sobre as
  detecções do `predict` (uma classe por caixa), como o sistema usa o modelo.

Na validação, escolhem-se o pedido de texto de cada classe para o SAM 3 (maior AP50-95) e o limiar de
cada detector (maior F1 médio); no teste, usam-se as escolhas gravadas na validação.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from faster_coco_eval import COCO, COCOeval_faster
from ultralytics import YOLO

from epi.data.analysis import MEDIUM_MAX, SMALL_MAX
from epi.data.convert import CLASSES
from epi.eval.ap import MatchedImages, ap50_and_ap50_95, bootstrap_ap
from epi.eval.matching import Boxes, match_image

RUNS = Path("runs/eval").resolve()
THRESHOLDS = np.round(np.arange(0.05, 0.96, 0.01), 2)
METRICS = ("AP50", "AP50-95")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--yolo", nargs="+", default=["yolov8s_640=runs/train/yolov8s_640/weights/best.pt@640"],
                        help="detectores YOLO no formato nome=pesos@tamanho; o primeiro é a referência")
    parser.add_argument("--sam3", type=Path, default=Path("runs/sam3/zero_shot"),
                        help="pasta com <conjunto>/predictions.csv; ignorada se não existir")
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/sh17_epi"))
    parser.add_argument("--data", type=Path, default=Path("configs/sh17_epi.yaml"))
    parser.add_argument("--out", type=Path, default=Path("reports/compare"))
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=1000, help="sorteios do bootstrap")
    return parser.parse_args()


def parse_yolo(spec: str) -> tuple[str, Path, int]:
    name, rest = spec.split("=", 1)
    weights, imgsz = rest.rsplit("@", 1)
    return name, Path(weights), int(imgsz)


def split_stems(dataset: Path, split: str) -> list[str]:
    return [Path(line).stem for line in (dataset / f"{split}.txt").read_text().split()]


def read_gt(dataset: Path, stems: list[str]) -> dict[str, tuple[Boxes, float]]:
    """Anotações normalizadas e o fator que leva um lado normalizado ao lado equivalente em 640 px."""
    index = pd.read_csv(dataset / "index.csv").set_index("stem")
    gts = {}
    for stem in stems:
        label = dataset / "labels" / f"{stem}.txt"
        values = np.loadtxt(label, ndmin=2) if label.stat().st_size else np.zeros((0, 5))
        cx, cy, w, h = values[:, 1:].T
        xyxy = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
        width, height = index.loc[stem, ["width", "height"]]
        gts[stem] = Boxes(xyxy, values[:, 0].astype(int)), float(np.sqrt(width * height) * 640 / max(width, height))
    return gts


def yolo_predict(weights: Path, imgsz: int, args: argparse.Namespace, stems: list[str]) -> pd.DataFrame:
    """Detecções do `predict`, uma classe por caixa, como o rastreamento usa o modelo."""
    model = YOLO(str(weights))
    rows = []
    for start in range(0, len(stems), args.batch):
        chunk = [str(args.dataset / "images" / f"{s}.jpg") for s in stems[start: start + args.batch]]
        for result in model.predict(source=chunk, conf=0.001, iou=0.7, imgsz=imgsz, max_det=300, verbose=False):
            for xyxy, cls, conf in zip(result.boxes.xyxyn.cpu().numpy(), result.boxes.cls.cpu().numpy(),
                                       result.boxes.conf.cpu().numpy()):
                rows.append({"stem": Path(result.path).stem, "class_name": CLASSES[int(cls)], "conf": float(conf),
                             "x0": xyxy[0], "y0": xyxy[1], "x1": xyxy[2], "y1": xyxy[3]})
    return pd.DataFrame(rows)


def yolo_val(name: str, weights: Path, imgsz: int, args: argparse.Namespace) -> tuple[dict, pd.DataFrame]:
    """mAP oficial do Ultralytics e as detecções que ele usou para calculá-lo."""
    metrics = YOLO(str(weights)).val(data=str(args.data), split=args.split, imgsz=imgsz, batch=args.batch,
                                     workers=0, plots=False, verbose=False, save_json=True, project=str(RUNS),
                                     name=f"compare_{args.split}_{name}", exist_ok=True)
    sizes = pd.read_csv(args.dataset / "index.csv").set_index("stem")[["width", "height"]]
    rows = []
    for item in json.loads((Path(metrics.save_dir) / "predictions.json").read_text(encoding="utf-8")):
        stem = Path(item["file_name"]).stem
        width, height = sizes.loc[stem]
        x, y, w, h = item["bbox"]
        rows.append({"stem": stem, "class_name": CLASSES[item["category_id"] - 1], "conf": item["score"],
                     "x0": x / width, "y0": y / height, "x1": (x + w) / width, "y1": (y + h) / height})
    return {"mAP50": float(metrics.box.map50), "mAP50-95": float(metrics.box.map)}, pd.DataFrame(rows)


def to_boxes(preds: pd.DataFrame) -> Boxes:
    return Boxes(preds[["x0", "y0", "x1", "y1"]].to_numpy(dtype=float),
                 preds["class_name"].map(CLASSES.index).to_numpy(dtype=int), preds["conf"].to_numpy(dtype=float))


def per_image(preds: pd.DataFrame, gts: dict[str, tuple[Boxes, float]]) -> list[tuple[Boxes, Boxes]]:
    grouped = dict(tuple(preds.groupby("stem")))
    empty = pd.DataFrame(columns=["x0", "y0", "x1", "y1", "class_name", "conf"])
    return [(to_boxes(grouped.get(stem, empty)), gt) for stem, (gt, _) in gts.items()]


def size_band(side: float) -> str:
    return "pequeno" if side < SMALL_MAX else "médio" if side < MEDIUM_MAX else "grande"


def counts(preds: pd.DataFrame, gts: dict, threshold: float) -> pd.DataFrame:
    """Acertos, falsos positivos e perdas por classe e faixa de tamanho, com IoU >= 0,5, num limiar."""
    rows = []
    for (pred, gt), (_, scale) in zip(per_image(preds[preds["conf"] >= threshold], gts), gts.values()):
        match = match_image(pred, gt, 0.5)
        for j, found in enumerate(match.gt_matched):
            side = np.sqrt((gt.xyxy[j, 2] - gt.xyxy[j, 0]) * (gt.xyxy[j, 3] - gt.xyxy[j, 1])) * scale
            rows.append({"class_name": CLASSES[gt.cls[j]], "size": size_band(side), "kind": "TP" if found else "FN"})
        rows += [{"class_name": CLASSES[pred.cls[i]], "size": None, "kind": "FP"}
                 for i, j in enumerate(match.pred_to_gt) if j < 0]
    return pd.DataFrame(rows)


def precision_recall(table: pd.DataFrame) -> pd.DataFrame:
    n = table.groupby(["class_name", "kind"]).size().unstack(fill_value=0).reindex(columns=["TP", "FP", "FN"],
                                                                                    fill_value=0)
    n["precision"] = n.TP / (n.TP + n.FP).replace(0, np.nan)
    n["recall"] = n.TP / (n.TP + n.FN).replace(0, np.nan)
    n["F1"] = 2 * n.precision * n.recall / (n.precision + n.recall)
    return n.reindex(CLASSES)


def best_threshold(preds: pd.DataFrame, gts: dict) -> float:
    scores = [precision_recall(counts(preds, gts, t))["F1"].fillna(0).mean() for t in THRESHOLDS]
    return float(THRESHOLDS[int(np.argmax(scores))])


def sam3_predictions(path: Path, gts: dict, prompts: dict | None) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Detecções do SAM 3 com um pedido por classe; sem escolha gravada, fica o de maior AP50-95."""
    candidates = pd.read_csv(path)
    ranking = []
    for (class_name, prompt), preds in candidates.groupby(["class_name", "prompt"]):
        table = ap50_and_ap50_95(MatchedImages.from_pairs(per_image(preds, gts)).ap(len(CLASSES)))
        ap50, ap50_95 = table[CLASSES.index(class_name)]
        ranking.append({"class_name": class_name, "prompt": prompt, "AP50": ap50, "AP50-95": ap50_95})
    ranking = pd.DataFrame(ranking).sort_values(["class_name", "AP50-95"], ascending=[True, False])
    if prompts is None:
        prompts = ranking.groupby("class_name").first()["prompt"].to_dict()
    chosen = candidates[[prompts.get(c) == p for c, p in zip(candidates["class_name"], candidates["prompt"])]]
    return chosen, prompts, ranking


def coco_map(preds: pd.DataFrame, gts: dict, sizes: pd.DataFrame) -> dict[str, float]:
    """mAP pela avaliação do COCO (segunda régua)."""
    ids = {stem: k + 1 for k, stem in enumerate(gts)}
    images, annotations = [], []
    for stem, (gt, _) in gts.items():
        width, height = sizes.loc[stem]
        images.append({"id": ids[stem], "width": int(width), "height": int(height)})
        for (x0, y0, x1, y1), c in zip(gt.xyxy * [width, height, width, height], gt.cls):
            annotations.append({"id": len(annotations) + 1, "image_id": ids[stem], "category_id": int(c) + 1,
                                "bbox": [x0, y0, x1 - x0, y1 - y0], "area": (x1 - x0) * (y1 - y0), "iscrowd": 0})
    truth = COCO()
    truth.dataset = {"images": images, "annotations": annotations,
                     "categories": [{"id": k + 1, "name": c} for k, c in enumerate(CLASSES)]}
    truth.createIndex()
    wh = sizes.loc[preds["stem"]].to_numpy()
    xyxy = preds[["x0", "y0", "x1", "y1"]].to_numpy() * np.hstack([wh, wh])
    detections = [{"image_id": ids[stem], "category_id": CLASSES.index(c) + 1, "score": float(score),
                   "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]]}
                  for stem, c, score, b in zip(preds["stem"], preds["class_name"], preds["conf"], xyxy)]
    evaluator = COCOeval_faster(truth, truth.loadRes(detections), "bbox", print_function=lambda *a, **k: None)
    evaluator.evaluate()
    evaluator.accumulate()
    # precision: (limiares de IoU, recall, classe, faixa de área, máximo de detecções);
    # fica a área "all" com até 100 detecções por imagem.
    precision = evaluator.eval["precision"][:, :, :, 0, -1]
    per_class = [precision[:, :, k][precision[:, :, k] > -1].mean() for k in range(len(CLASSES))]
    per_class50 = [precision[0, :, k][precision[0, :, k] > -1].mean() for k in range(len(CLASSES))]
    return {"mAP50": float(np.mean(per_class50)), "mAP50-95": float(np.mean(per_class)),
            **{f"AP50-95 {c}": float(v) for c, v in zip(CLASSES, per_class)}}


def interval(values: np.ndarray) -> tuple[float, float]:
    low, high = np.nanpercentile(values, [2.5, 97.5])
    return float(low), float(high)


def ap_summary(point: dict[str, np.ndarray], boot: dict[str, np.ndarray], reference: str) -> pd.DataFrame:
    """AP pontual, intervalo de 95% e diferença pareada para a referência, por classe e na média.

    `point` e `boot` trazem AP50 e AP50-95 na última dimensão: (classes, 2) e (sorteios, classes, 2).
    """
    rows = []
    for name, table in point.items():
        for k, metric in enumerate(METRICS):
            values = {**{c: table[i, k] for i, c in enumerate(CLASSES)}, "todas": np.nanmean(table[:, k])}
            draws = {**{c: boot[name][:, i, k] for i, c in enumerate(CLASSES)},
                     "todas": np.nanmean(boot[name][:, :, k], axis=1)}
            ref = {**{c: boot[reference][:, i, k] for i, c in enumerate(CLASSES)},
                   "todas": np.nanmean(boot[reference][:, :, k], axis=1)}
            for class_name, value in values.items():
                low, high = interval(draws[class_name])
                row = {"detector": name, "class_name": class_name, "metric": metric, "value": value,
                       "ci_low": low, "ci_high": high}
                if name != reference:
                    diff = draws[class_name] - ref[class_name]
                    row["diff_vs_ref"] = value - (point[reference][CLASSES.index(class_name), k]
                                                  if class_name != "todas" else np.nanmean(point[reference][:, k]))
                    row["diff_ci_low"], row["diff_ci_high"] = interval(diff)
                rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    stems = split_stems(args.dataset, args.split)
    gts = read_gt(args.dataset, stems)
    choices_path = args.out / "choices_from_val.json"
    saved = json.loads(choices_path.read_text(encoding="utf-8")) if args.split == "test" else None

    for_ap, for_counts, official = {}, {}, {}
    for spec in args.yolo:
        name, weights, imgsz = parse_yolo(spec)
        official[name], for_ap[name] = yolo_val(name, weights, imgsz, args)
        for_counts[name] = yolo_predict(weights, imgsz, args, stems)
    prompts = None
    sam3_file = args.sam3 / args.split / "predictions.csv"
    if sam3_file.exists():
        sam3, prompts, ranking = sam3_predictions(sam3_file, gts, saved["prompts"] if saved else None)
        ranking.to_csv(args.out / f"prompts_{args.split}.csv", index=False, lineterminator="\n",
                       float_format="%.4f")
        for_ap["sam3"] = for_counts["sam3"] = sam3

    if saved:
        thresholds = saved["thresholds"]
    else:
        thresholds = {name: best_threshold(preds, gts) for name, preds in for_counts.items()}
        choices_path.write_text(json.dumps({"prompts": prompts, "thresholds": thresholds}, indent=2,
                                           ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")

    matched = {name: MatchedImages.from_pairs(per_image(preds, gts)) for name, preds in for_ap.items()}
    point = {name: ap50_and_ap50_95(m.ap(len(CLASSES))) for name, m in matched.items()}
    boot = bootstrap_ap(matched, len(CLASSES), rounds=args.rounds)
    reference = parse_yolo(args.yolo[0])[0]
    ap = ap_summary(point, boot, reference)
    ap.to_csv(args.out / f"ap_{args.split}.csv", index=False, lineterminator="\n", float_format="%.4f")

    pr, sizes = [], []
    for name, preds in for_counts.items():
        table = counts(preds, gts, thresholds[name])
        pr.append(precision_recall(table).assign(detector=name, threshold=thresholds[name]))
        found = table[table.kind != "FP"].assign(hit=lambda t: t.kind == "TP")
        recall = found.groupby(["class_name", "size"])["hit"].agg(recall="mean", instances="size")
        sizes.append(recall.assign(detector=name))
    pd.concat(pr).reset_index().to_csv(args.out / f"counts_{args.split}.csv", index=False, lineterminator="\n",
                                       float_format="%.4f")
    pd.concat(sizes).reset_index().to_csv(args.out / f"recall_by_size_{args.split}.csv", index=False,
                                          lineterminator="\n", float_format="%.4f")
    sizes = pd.read_csv(args.dataset / "index.csv").set_index("stem")[["width", "height"]]
    check = {name: {"this_ruler": {"mAP50": float(np.nanmean(point[name][:, 0])),
                                   "mAP50-95": float(np.nanmean(point[name][:, 1]))},
                    "coco": coco_map(preds, gts, sizes)} for name, preds in for_ap.items()}
    for name, value in official.items():
        check[name]["ultralytics"] = value
    (args.out / f"ruler_check_{args.split}.json").write_text(json.dumps(check, indent=2) + "\n",
                                                              encoding="utf-8", newline="\n")
    pd.set_option("display.width", 200)
    print(ap[ap.metric == "AP50-95"].round(3).to_string(index=False))
    print(json.dumps(check, indent=2))


if __name__ == "__main__":
    main()
