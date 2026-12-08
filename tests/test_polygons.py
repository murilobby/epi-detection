import numpy as np

from epi.seg.polygons import (
    box_polygon,
    mask_box,
    mask_iou,
    mask_to_polygons,
    merge_polygons,
    polygon_mask,
    yolo_seg_line,
)


def square_mask(shape, x0, y0, x1, y1):
    mask = np.zeros(shape, dtype=bool)
    mask[y0:y1, x0:x1] = True
    return mask


def test_square_becomes_four_points_that_redraw_the_mask():
    mask = square_mask((50, 60), 10, 5, 30, 25)
    polygons = mask_to_polygons(mask, epsilon=1.0, min_area=1)
    assert len(polygons) == 1 and len(polygons[0]) == 4
    assert mask_iou(polygon_mask(polygons[0], mask.shape), mask) > 0.9


def test_small_pieces_are_dropped_and_the_largest_comes_first():
    shape = (50, 60)
    mask = square_mask(shape, 0, 0, 4, 4) | square_mask(shape, 20, 20, 40, 40) | square_mask(shape, 50, 0, 51, 1)
    polygons = mask_to_polygons(mask, epsilon=1.0, min_area=4)
    assert len(polygons) == 2
    assert np.ptp(polygons[0][:, 0]) > np.ptp(polygons[1][:, 0])


def test_merged_pieces_keep_the_area_of_both():
    mask = square_mask((60, 80), 5, 5, 25, 25) | square_mask((60, 80), 45, 30, 70, 55)
    polygons = mask_to_polygons(mask, epsilon=1.0, min_area=1)
    merged = merge_polygons(polygons)
    assert mask_iou(polygon_mask(merged, mask.shape), mask) > 0.9


def test_mask_box_and_empty_mask():
    mask = square_mask((20, 20), 3, 4, 9, 12)
    assert mask_box(mask).tolist() == [3, 4, 9, 12]
    assert mask_box(np.zeros((5, 5), dtype=bool)) is None


def test_yolo_seg_line_is_normalized_and_clipped():
    line = yolo_seg_line(2, box_polygon(np.array([-10.0, 0.0, 50.0, 100.0])), width=100, height=200)
    values = [float(v) for v in line.split()[1:]]
    assert line.split()[0] == "2" and len(values) == 8
    assert values[:4] == [0.0, 0.0, 0.5, 0.0]
    assert all(0.0 <= v <= 1.0 for v in values)
