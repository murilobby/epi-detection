"""Gera polígonos de segmentação para as caixas anotadas do SH17, pedindo cada objeto ao SAM 3 pela caixa.

O SAM 3 recebe a imagem e as caixas da anotação e devolve máscaras por caixa, no modo do SAM 2
(`Sam3TrackerModel`). A classe vem da anotação. Cada máscara vira um polígono no formato de
segmentação do YOLO, e cada objeto ganha uma linha de checagem no `instances.csv`: quanto a máscara
concorda com a caixa anotada e quanto se perde ao transformá-la em polígono.

Escolha da máscara: a máscara única do modelo, exceto para cabeças. Numa caixa de cabeça, a máscara
única costuma cobrir só o cabelo (um terço das cabeças da validação ocupava menos de metade da caixa);
das três alternativas que o modelo oferece, a segunda cobre rosto e cabelo. Depois, toda máscara é
recortada pela caixa anotada, que delimita o objeto; a fração que estava dentro dela antes do recorte
fica registrada (`mask_inside_box`).

A execução pode ser interrompida e retomada: imagens já registradas no `instances.csv` são puladas.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import Sam3TrackerModel, Sam3TrackerProcessor

from epi.data.convert import CLASSES
from epi.eval.matching import iou_matrix
from epi.seg.polygons import box_polygon, mask_box, mask_iou, mask_to_polygons, merge_polygons, polygon_mask, \
    yolo_seg_line

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
# Classe -> índice da máscara alternativa usada no lugar da máscara única (ver o texto do módulo).
ALTERNATIVE_MASK = {"head": 1}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/sh17_epi"))
    parser.add_argument("--out", type=Path, default=Path("data/processed/sh17_epi_seg"))
    parser.add_argument("--splits", nargs="+", default=["val", "test", "train"])
    parser.add_argument("--model", default="facebook/sam3")
    parser.add_argument("--dtype", choices=tuple(DTYPES), default="float32")
    parser.add_argument("--epsilon", type=float, default=1.0, help="tolerância da simplificação do contorno, em px")
    parser.add_argument("--min-area", type=float, default=4.0, help="área mínima de um pedaço da máscara, em px")
    parser.add_argument("--limit", type=int, default=None, help="processa só as N primeiras imagens de cada conjunto")
    return parser.parse_args()


def split_stems(dataset: Path, split: str) -> list[str]:
    return [Path(line).stem for line in (dataset / f"{split}.txt").read_text().split()]


def read_boxes(label: Path, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Classes e caixas (x0, y0, x1, y1) em pixels da imagem processada."""
    values = np.loadtxt(label, ndmin=2) if label.stat().st_size else np.zeros((0, 5))
    cx, cy, w, h = values[:, 1:].T
    xyxy = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1) * [width, height, width, height]
    return values[:, 0].astype(int), xyxy


def predict_masks(model: Sam3TrackerModel, processor: Sam3TrackerProcessor, image: Image.Image,
                  boxes: np.ndarray, alternative: np.ndarray, dtype: torch.dtype,
                  chunk: int = 32) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Máscaras booleanas (caixas, altura, largura), a qualidade (IoU) estimada pelo modelo e a
    probabilidade de haver objeto, uma de cada por caixa, e o tempo em segundos (rede e ampliação das máscaras).

    `alternative` traz, por caixa, o índice da máscara alternativa a usar, ou -1 para a máscara única.
    """
    inputs = processor(images=image, input_boxes=[boxes.tolist()], return_tensors="pt").to(model.device)
    masks = np.zeros((len(boxes), image.height, image.width), dtype=bool)
    quality, presence = np.zeros(len(boxes)), np.zeros(len(boxes))
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        # O codificador da imagem roda uma vez; as caixas vão em grupos, porque o decodificador
        # replica as características da imagem para cada caixa.
        embeddings = model.get_image_embeddings(inputs["pixel_values"].to(dtype))
        for multimask in (False, True):
            chosen = np.flatnonzero((alternative >= 0) == multimask)
            for first in range(0, len(chosen), chunk):
                group = chosen[first: first + chunk]
                outputs = model(image_embeddings=embeddings, input_boxes=inputs["input_boxes"][:, group.tolist()],
                                multimask_output=multimask)
                pick = torch.as_tensor(alternative[group] if multimask else np.zeros(len(group), dtype=int))
                rows = torch.arange(len(group))
                # Amplia ao tamanho da imagem por grupo, para não manter todas as máscaras em float de uma vez.
                post = processor.post_process_masks(outputs.pred_masks.float().cpu(), inputs["original_sizes"])[0]
                masks[group] = post[rows, pick].numpy().astype(bool)
                quality[group] = outputs.iou_scores.float().cpu()[0, rows, pick].numpy()
                presence[group] = torch.sigmoid(outputs.object_score_logits.float().cpu())[0, :, 0].numpy()
    torch.cuda.synchronize()
    return masks, quality, presence, time.perf_counter() - start


def describe_instance(mask: np.ndarray, box: np.ndarray, args: argparse.Namespace) -> tuple[np.ndarray, dict]:
    """Polígono do objeto, a partir da máscara recortada pela caixa, e as medidas de checagem; sem
    máscara útil, o polígono é a própria caixa."""
    x0, y0, x1, y1 = np.clip(np.round(box), 0, None).astype(int)
    inside = np.zeros_like(mask)
    inside[y0:y1, x0:x1] = mask[y0:y1, x0:x1]
    raw_area, mask = int(mask.sum()), inside
    polygons = mask_to_polygons(mask, args.epsilon, args.min_area)
    fallback = not polygons
    polygon = box_polygon(box) if fallback else merge_polygons(polygons)
    area = int(mask.sum())
    found = mask_box(mask)
    return polygon, {
        "mask_area": area,
        "box_fill": area / max((box[2] - box[0]) * (box[3] - box[1]), 1e-9),
        "mask_box_iou": 0.0 if found is None else float(iou_matrix(found[None], box[None])[0, 0]),
        "mask_inside_box": area / raw_area if raw_area else 0.0,
        "pieces": len(polygons),
        "points": len(polygon),
        "polygon_iou": 0.0 if fallback else mask_iou(polygon_mask(polygon, mask.shape), mask),
        "fallback_box": fallback,
    }


def segment_image(model, processor, stem: str, split: str, args: argparse.Namespace,
                  dtype: torch.dtype) -> tuple[list[dict], float | None]:
    image = Image.open(args.dataset / "images" / f"{stem}.jpg").convert("RGB")
    width, height = image.size
    classes, boxes = read_boxes(args.dataset / "labels" / f"{stem}.txt", width, height)
    lines, rows, seconds = [], [], None
    if len(classes):
        alternative = np.array([ALTERNATIVE_MASK.get(CLASSES[c], -1) for c in classes])
        masks, scores, presence, seconds = predict_masks(model, processor, image, boxes, alternative, dtype)
        for k, (class_id, box) in enumerate(zip(classes, boxes)):
            polygon, checks = describe_instance(masks[k], box, args)
            lines.append(yolo_seg_line(int(class_id), polygon, width, height))
            side = np.sqrt((box[2] - box[0]) * (box[3] - box[1]))
            rows.append({"stem": stem, "split": split, "instance": k, "class_name": CLASSES[class_id],
                         # Lado equivalente com o lado maior em 640 px, como na análise do dataset.
                         "side_640": float(side * 640 / max(width, height)), "sam_iou_score": float(scores[k]),
                         "sam_presence": float(presence[k]), **checks})
    (args.out / "labels" / f"{stem}.txt").write_text("".join(f"{line}\n" for line in lines), newline="\n")
    return rows, seconds


def link_images(dataset: Path, out: Path) -> None:
    """Liga as imagens na pasta nova sem copiar, para o Ultralytics achar `labels/` ao lado de `images/`."""
    (out / "images").mkdir(parents=True, exist_ok=True)
    for source in (dataset / "images").glob("*.jpg"):
        target = out / "images" / source.name
        if not target.exists():
            try:
                os.link(source, target)
            except OSError:
                shutil.copy2(source, target)
    for split in ("train", "val", "test"):
        shutil.copy2(dataset / f"{split}.txt", out / f"{split}.txt")


def main() -> None:
    args = parse_args()
    (args.out / "labels").mkdir(parents=True, exist_ok=True)
    dtype = DTYPES[args.dtype]
    model = Sam3TrackerModel.from_pretrained(args.model, dtype=dtype).to("cuda").eval()
    processor = Sam3TrackerProcessor.from_pretrained(args.model)

    table_path = args.out / "instances.csv"
    timing_path = args.out / "timing.csv"
    done = set(pd.read_csv(timing_path, usecols=["stem"])["stem"]) if timing_path.exists() else set()
    torch.cuda.reset_peak_memory_stats()
    for split in args.splits:
        stems = [s for s in split_stems(args.dataset, split)[: args.limit] if s not in done]
        print(f"{split}: {len(stems)} imagens a processar")
        for count, stem in enumerate(stems, start=1):
            rows, seconds = segment_image(model, processor, stem, split, args, dtype)
            # Sem objetos, a imagem não gera linha no instances.csv; registra-se só o tempo, para não refazê-la.
            if rows:
                pd.DataFrame(rows).to_csv(table_path, mode="a", header=not table_path.exists(), index=False,
                                          lineterminator="\n")
            pd.DataFrame([{"stem": stem, "split": split, "instances": len(rows), "seconds": seconds}]).to_csv(
                timing_path, mode="a", header=not timing_path.exists(), index=False, lineterminator="\n")
            if count % 200 == 0 or count == len(stems):
                print(f"  {count}/{len(stems)}", flush=True)

    link_images(args.dataset, args.out)
    run = {"model": args.model, "dtype": args.dtype, "epsilon_px": args.epsilon, "min_area_px": args.min_area,
           "alternative_mask": ALTERNATIVE_MASK, "clipped_to_box": True,
           "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20),
           "gpu": torch.cuda.get_device_name(), "torch": torch.__version__}
    (args.out / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(run, indent=2))


if __name__ == "__main__":
    main()
