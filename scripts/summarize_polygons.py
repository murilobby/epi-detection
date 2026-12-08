"""Resume a checagem automática dos polígonos do SAM 3, por conjunto, classe e faixa de tamanho.

Sem máscaras de referência no SH17, a checagem compara a máscara com a caixa anotada:
- `mask_box_iou`: IoU entre a caixa que envolve a máscara (já recortada pela caixa anotada) e a
  caixa anotada. Baixo indica máscara que cobriu só parte do objeto;
- `mask_inside_box`: fração da máscara do modelo que estava dentro da caixa anotada, antes do recorte;
- `box_fill`: fração da caixa anotada ocupada pela máscara;
- `polygon_iou`: IoU entre o polígono gravado e a máscara (perda ao virar polígono);
- `fallback_box`: máscara vazia, gravada como o retângulo da caixa.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from epi.data.analysis import MEDIUM_MAX, SMALL_MAX
from epi.data.convert import CLASSES

SUSPECT_IOU = 0.5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seg", type=Path, default=Path("data/processed/sh17_epi_seg"))
    parser.add_argument("--out", type=Path, default=Path("reports/sam3/polygons"))
    return parser.parse_args()


def summarize(groups) -> pd.DataFrame:
    return groups.agg(
        instances=("mask_box_iou", "size"),
        mask_box_iou_median=("mask_box_iou", "median"),
        suspect_pct=("mask_box_iou", lambda s: (s < SUSPECT_IOU).mean() * 100),
        mask_inside_box_median=("mask_inside_box", "median"),
        box_fill_median=("box_fill", "median"),
        polygon_iou_median=("polygon_iou", "median"),
        several_pieces_pct=("pieces", lambda s: (s > 1).mean() * 100),
        points_median=("points", "median"),
        fallback_box=("fallback_box", "sum"),
    )


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(args.seg / "instances.csv")
    table["size"] = pd.cut(table["side_640"], [0, SMALL_MAX, MEDIUM_MAX, float("inf")], right=False,
                           labels=["pequeno", "médio", "grande"])
    table["class_name"] = pd.Categorical(table["class_name"], CLASSES)

    by_class = summarize(table.groupby(["split", "class_name"], observed=True))
    by_size = summarize(table.groupby(["class_name", "size"], observed=True))
    timing = pd.read_csv(args.seg / "timing.csv").dropna(subset=["seconds"])

    by_class.round(3).to_csv(args.out / "by_split_and_class.csv", lineterminator="\n")
    by_size.round(3).to_csv(args.out / "by_class_and_size.csv", lineterminator="\n")
    pd.DataFrame([{"images_with_objects": len(timing), "seconds_median": timing.seconds.median(),
                   "hours_total": timing.seconds.sum() / 3600}]).round(3).to_csv(
        args.out / "timing.csv", index=False, lineterminator="\n")
    pd.set_option("display.width", 200)
    print(by_class.round(3).to_string())
    print()
    print(by_size.round(3).to_string())
    print(f"\ntempo: mediana {timing.seconds.median():.3f} s por imagem, total {timing.seconds.sum() / 3600:.2f} h")


if __name__ == "__main__":
    main()
