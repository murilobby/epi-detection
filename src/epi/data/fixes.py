"""Correções manuais de rótulos: remover anotações erradas e acrescentar objetos sem anotação.

Cada correção é uma linha de um CSV com a imagem, a ação (`add` ou `remove`), a classe, a caixa
normalizada (x0, y0, x1, y1) e o motivo. Uma remoção precisa casar com exatamente uma anotação da
mesma classe; um acréscimo não pode repetir uma anotação que já existe nem outro acréscimo.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from epi.data.convert import CLASSES
from epi.eval.matching import iou_matrix

ACTIONS = ("add", "remove")
COLUMNS = ["stem", "action", "class_name", "x0", "y0", "x1", "y1", "reason"]
XYXY = ["x0", "y0", "x1", "y1"]


def validate_fixes(fixes: pd.DataFrame, allowed_stems: set[str]) -> None:
    """Recusa o arquivo inteiro se alguma linha estiver malformada ou fora das imagens permitidas."""
    missing = [c for c in COLUMNS if c not in fixes.columns]
    if missing:
        raise ValueError(f"colunas ausentes: {missing}")
    problems = []
    for number, fix in enumerate(fixes.itertuples(index=False), start=2):
        box = np.array([fix.x0, fix.y0, fix.x1, fix.y1], dtype=float)
        if fix.stem not in allowed_stems:
            problems.append(f"linha {number}: {fix.stem} não está entre as imagens permitidas")
        if fix.action not in ACTIONS:
            problems.append(f"linha {number}: ação {fix.action!r} desconhecida")
        if fix.class_name not in CLASSES:
            problems.append(f"linha {number}: classe {fix.class_name!r} desconhecida")
        if not (np.all((box >= 0) & (box <= 1)) and box[0] < box[2] and box[1] < box[3]):
            problems.append(f"linha {number}: caixa inválida {box.tolist()}")
        if not isinstance(fix.reason, str) or not fix.reason.strip():
            problems.append(f"linha {number}: falta o motivo")
    duplicated = fixes.duplicated(subset=["stem", "action", "class_name", *XYXY])
    problems += [f"linha {i + 2}: correção repetida" for i in np.flatnonzero(duplicated)]
    if problems:
        raise ValueError("\n".join(problems))


def labels_to_xyxy(labels: np.ndarray) -> np.ndarray:
    cx, cy, w, h = labels[:, 1:5].T
    return np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)


def apply_fixes(labels: np.ndarray, fixes: pd.DataFrame, min_iou: float = 0.9,
                max_duplicate_iou: float = 0.5) -> np.ndarray:
    """Aplica as correções de uma imagem às linhas YOLO (classe, cx, cy, w, h) e devolve as novas linhas.

    As remoções vêm antes dos acréscimos, e cada acréscimo é comparado com o que sobrou e com os
    acréscimos anteriores; assim a ordem das linhas no CSV não muda o resultado.
    """
    labels = labels.reshape(-1, 5)
    keep = np.ones(len(labels), dtype=bool)
    added = []
    fixes = fixes.sort_values("action", key=lambda action: action != "remove", kind="stable")
    for fix in fixes.itertuples(index=False):
        class_id = CLASSES.index(fix.class_name)
        box = np.array([[fix.x0, fix.y0, fix.x1, fix.y1]], dtype=float)
        if fix.action == "remove":
            iou = iou_matrix(box, labels_to_xyxy(labels))[0] if len(labels) else np.zeros(0)
            hits = np.flatnonzero((labels[:, 0] == class_id) & keep & (iou >= min_iou))
            if len(hits) != 1:
                raise ValueError(f"{fix.stem}: remover {fix.class_name} casa com {len(hits)} anotações")
            keep[hits[0]] = False
        else:
            current = np.vstack([labels[keep], np.array(added, dtype=float).reshape(-1, 5)])
            iou = iou_matrix(box, labels_to_xyxy(current))[0] if len(current) else np.zeros(0)
            if np.any((current[:, 0] == class_id) & (iou >= max_duplicate_iou)):
                raise ValueError(f"{fix.stem}: {fix.class_name} acrescentado repete uma anotação existente")
            x0, y0, x1, y1 = box[0]
            added.append([class_id, (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0])
    return np.vstack([labels[keep], np.array(added, dtype=float).reshape(-1, 5)])


def format_labels(labels: np.ndarray) -> str:
    return "".join(f"{int(c)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n" for c, cx, cy, w, h in labels)
