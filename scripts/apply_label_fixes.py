"""Gera um dataset com as correções de rótulos de `configs/label_fixes.csv` aplicadas ao treino.

As correções vêm da revisão visual dos candidatos de `scripts/audit_labels_sam3.py`. Só o treino
pode ser corrigido: mudar validação ou teste com candidatos do SAM 3 favoreceria o SAM 3 na
comparação. As imagens são ligadas sem cópia, e os rótulos sem correção são copiados byte a byte.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from epi.data.files import link_images
from epi.data.fixes import apply_fixes, format_labels, validate_fixes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/sh17_epi"))
    parser.add_argument("--fixes", type=Path, default=Path("configs/label_fixes.csv"))
    parser.add_argument("--out", type=Path, default=Path("data/processed/sh17_epi_fixed"))
    return parser.parse_args()


def split_stems(dataset: Path, split: str) -> list[str]:
    return [Path(line).stem for line in (dataset / f"{split}.txt").read_text().split()]


def main() -> None:
    args = parse_args()
    fixes = pd.read_csv(args.fixes, encoding="utf-8")
    validate_fixes(fixes, allowed_stems=set(split_stems(args.dataset, "train")))
    if args.out.resolve() == args.dataset.resolve():
        raise SystemExit("--out precisa ser diferente de --dataset")

    labels_out = args.out / "labels"
    if labels_out.exists():
        shutil.rmtree(labels_out)
    labels_out.mkdir(parents=True)
    by_stem = dict(tuple(fixes.groupby("stem")))
    for source in sorted((args.dataset / "labels").glob("*.txt")):
        if source.stem in by_stem:
            labels = np.loadtxt(source, ndmin=2) if source.stat().st_size else np.zeros((0, 5))
            fixed = apply_fixes(labels, by_stem[source.stem])
            (labels_out / source.name).write_text(format_labels(fixed), encoding="utf-8", newline="\n")
        else:
            shutil.copy2(source, labels_out / source.name)
    link_images(args.dataset, args.out)

    counts = fixes.groupby(["class_name", "action"]).size()
    summary = {
        "source": args.dataset.as_posix(),
        "fixes": args.fixes.as_posix(),
        "fixes_sha256": hashlib.sha256(args.fixes.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        "images_changed": len(by_stem),
        "counts": {f"{c}/{a}": int(n) for (c, a), n in counts.items()},
    }
    (args.out / "fixes_applied.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                                                 encoding="utf-8", newline="\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
