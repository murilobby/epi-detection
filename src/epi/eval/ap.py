"""mAP com o mesmo casamento e a mesma integração do Ultralytics, para avaliar detecções vindas de fora dele.

Serve para comparar, com uma régua só, o YOLOv8s e o SAM 3 sem treino. O casamento segue o
`match_predictions` do validador do Ultralytics, e a área sob a curva, o `ap_per_class` e o
`compute_ap` dele (interpolação em 101 pontos, como no COCO). Reimplementado aqui para não depender
do Ultralytics nos testes; `scripts/compare_detectors.py` confere que o resultado bate com o dele.

Também calcula intervalos de confiança por bootstrap, sorteando imagens com reposição: as imagens
são a unidade independente, e os objetos de uma mesma imagem não são.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from epi.eval.matching import Boxes, iou_matrix

IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)
EPS = 1e-16


def match_predictions(pred: Boxes, gt: Boxes) -> np.ndarray:
    """Matriz (detecções, 10) que diz se cada detecção acerta em cada limiar de IoU de 0,50 a 0,95.

    É o casamento do Ultralytics: em cada limiar, cada detecção fica com a anotação da mesma classe
    de maior IoU, e cada anotação fica com a primeira das detecções que a escolheram. O Ultralytics
    recebe as detecções do NMS já em ordem de confiança, então "primeira" é "mais confiante"; aqui a
    ordem é imposta, para que o resultado não dependa da ordem em que as detecções chegam.
    """
    correct = np.zeros((len(pred.cls), len(IOU_THRESHOLDS)), dtype=bool)
    if len(pred.cls) == 0 or len(gt.cls) == 0:
        return correct
    order = np.argsort(-pred.conf, kind="stable")
    iou = iou_matrix(gt.xyxy, pred.xyxy[order]) * (gt.cls[:, None] == pred.cls[order][None, :])
    for k, threshold in enumerate(IOU_THRESHOLDS):
        pairs = np.argwhere(iou >= threshold)
        if len(pairs) == 0:
            continue
        if len(pairs) > 1:
            pairs = pairs[iou[pairs[:, 0], pairs[:, 1]].argsort()[::-1]]
            pairs = pairs[np.unique(pairs[:, 1], return_index=True)[1]]
            pairs = pairs[np.unique(pairs[:, 0], return_index=True)[1]]
        correct[order[pairs[:, 1]], k] = True
    return correct


def area_under_pr(recall: np.ndarray, precision: np.ndarray) -> float:
    """Área sob a curva precisão-recall, com o envelope da precisão e 101 pontos de recall."""
    mrec = np.concatenate(([0.0], recall, [recall[-1] if len(recall) else 1.0], [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0], [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    return float(np.trapezoid(np.interp(x, mrec, mpre), x))


def ap_table(correct: np.ndarray, conf: np.ndarray, pred_cls: np.ndarray, target_cls: np.ndarray,
             num_classes: int) -> np.ndarray:
    """AP por classe e limiar de IoU, com forma (classes, 10); NaN para classe sem anotação."""
    table = np.full((num_classes, correct.shape[1]), np.nan)
    order = np.argsort(-conf)
    correct, pred_cls = correct[order], pred_cls[order]
    classes, counts = np.unique(target_cls, return_counts=True)
    for c, n_labels in zip(classes, counts):
        mine = pred_cls == c
        table[c] = 0.0
        if not mine.any():
            continue
        tp = correct[mine].cumsum(0)
        fp = (1 - correct[mine]).cumsum(0)
        recall, precision = tp / (n_labels + EPS), tp / (tp + fp)
        table[c] = [area_under_pr(recall[:, j], precision[:, j]) for j in range(correct.shape[1])]
    return table


@dataclass(frozen=True)
class MatchedImages:
    """Casamento de cada imagem guardado uma vez, para recalcular o AP em qualquer subconjunto de imagens."""

    correct: list[np.ndarray]
    conf: list[np.ndarray]
    pred_cls: list[np.ndarray]
    target_cls: list[np.ndarray]

    @classmethod
    def from_pairs(cls, images: Sequence[tuple[Boxes, Boxes]]) -> MatchedImages:
        return cls([match_predictions(pred, gt) for pred, gt in images], [pred.conf for pred, _ in images],
                   [pred.cls for pred, _ in images], [gt.cls for _, gt in images])

    def ap(self, num_classes: int, indices: np.ndarray | None = None) -> np.ndarray:
        idx = range(len(self.correct)) if indices is None else indices
        return ap_table(np.concatenate([self.correct[i] for i in idx]), np.concatenate([self.conf[i] for i in idx]),
                        np.concatenate([self.pred_cls[i] for i in idx]),
                        np.concatenate([self.target_cls[i] for i in idx]), num_classes)


def ap50_and_ap50_95(table: np.ndarray) -> np.ndarray:
    """Reduz a tabela (classes, limiares de IoU) às colunas AP50 e AP50-95."""
    return np.stack([table[:, 0], table.mean(axis=1)], axis=1)


def average_precision(images: Sequence[tuple[Boxes, Boxes]], num_classes: int) -> np.ndarray:
    """AP por classe e limiar de IoU para uma lista de (detecções, anotações), uma por imagem."""
    return MatchedImages.from_pairs(images).ap(num_classes)


def bootstrap_ap(detectors: dict[str, MatchedImages], num_classes: int, rounds: int = 1000,
                 seed: int = 0) -> dict[str, np.ndarray]:
    """AP50 e AP50-95 de cada detector em `rounds` sorteios de imagens com reposição.

    Os detectores recebem os mesmos sorteios, para que a diferença entre eles seja pareada. Cada
    resultado tem forma (rounds, classes, 2), com AP50 e AP50-95 na última dimensão.
    """
    rng = np.random.default_rng(seed)
    n_images = len(next(iter(detectors.values())).correct)
    draws = rng.integers(0, n_images, size=(rounds, n_images))
    result = {}
    for name, matched in detectors.items():
        tables = [matched.ap(num_classes, indices) for indices in draws]
        result[name] = np.stack([ap50_and_ap50_95(t) for t in tables])
    return result
