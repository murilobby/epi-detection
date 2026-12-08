"""Operações de arquivo compartilhadas pelos scripts que derivam datasets novos do processado."""

from __future__ import annotations

import os
import shutil
from pathlib import Path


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
