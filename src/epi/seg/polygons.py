"""Conversão de máscaras binárias em polígonos no formato de segmentação do YOLO."""

from __future__ import annotations

import cv2
import numpy as np


def mask_to_polygons(mask: np.ndarray, epsilon: float, min_area: float) -> list[np.ndarray]:
    """Contornos externos da máscara, simplificados, do maior para o menor; cada um com forma (N, 2) em pixels.

    Buracos são ignorados, porque o formato do YOLO não os representa. Pedaços com área menor que
    `min_area` pixels são descartados como ruído.
    """
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    polygons = []
    for contour in contours:
        if cv2.contourArea(contour) < min_area:
            continue
        simplified = cv2.approxPolyDP(contour, epsilon, closed=True).reshape(-1, 2)
        if len(simplified) >= 3:
            polygons.append(simplified.astype(np.float64))
    return sorted(polygons, key=lambda p: -cv2.contourArea(p.astype(np.float32)))


def merge_polygons(polygons: list[np.ndarray]) -> np.ndarray:
    """Une vários pedaços num polígono só, ligando-os pelos pontos mais próximos.

    O YOLO aceita um polígono por objeto. É o procedimento do `merge_multi_segment` do Ultralytics,
    usado no conversor de COCO dele: cada ligação é percorrida na ida e na volta e vira uma linha de
    largura zero, sem acrescentar área.
    """
    if len(polygons) == 1:
        return polygons[0]
    pieces = [p.copy() for p in polygons]
    links: list[list[int]] = [[] for _ in pieces]
    for i in range(1, len(pieces)):
        distances = ((pieces[i - 1][:, None, :] - pieces[i][None, :, :]) ** 2).sum(-1)
        a, b = np.unravel_index(np.argmin(distances), distances.shape)
        links[i - 1].append(int(a))
        links[i].append(int(b))

    path = []
    last = len(pieces) - 1
    # Ida: cada pedaço começa no ponto de ligação com o anterior; os do meio param no ponto da ligação seguinte.
    for i, link in enumerate(links):
        if len(link) == 2 and link[0] > link[1]:
            link = link[::-1]
            pieces[i] = pieces[i][::-1, :]
        pieces[i] = np.roll(pieces[i], -link[0], axis=0)
        pieces[i] = np.concatenate([pieces[i], pieces[i][:1]])
        if i in {0, last}:
            path.append(pieces[i])
        else:
            path.append(pieces[i][: link[1] - link[0] + 1])
    # Volta: completa os pedaços do meio, do último para o primeiro.
    for i in range(last - 1, 0, -1):
        path.append(pieces[i][abs(links[i][1] - links[i][0]):])
    return np.concatenate(path, axis=0)


def polygon_mask(polygon: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Rasteriza o polígono numa máscara booleana do tamanho `shape` (altura, largura)."""
    canvas = np.zeros(shape, dtype=np.uint8)
    cv2.fillPoly(canvas, [np.round(polygon).astype(np.int32)], 1)
    return canvas.astype(bool)


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def mask_box(mask: np.ndarray) -> np.ndarray | None:
    """Caixa (x0, y0, x1, y1) em pixels que envolve a máscara, com o canto final exclusivo; None se vazia."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=np.float64)


def box_polygon(xyxy: np.ndarray) -> np.ndarray:
    x0, y0, x1, y1 = xyxy
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)


def yolo_seg_line(class_id: int, polygon: np.ndarray, width: int, height: int) -> str:
    """Linha `classe x1 y1 x2 y2 ...` com as coordenadas normalizadas e limitadas a [0, 1]."""
    normalized = np.clip(polygon / [width, height], 0.0, 1.0)
    return " ".join([str(class_id), *(f"{v:.6f}" for v in normalized.reshape(-1))])
