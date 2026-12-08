import numpy as np

from epi.eval.ap import MatchedImages, average_precision, bootstrap_ap, match_predictions
from epi.eval.matching import Boxes


def test_each_annotation_goes_to_the_most_confident_detection_that_reaches_the_threshold():
    gt = Boxes(np.array([[0.0, 0.0, 10.0, 10.0]]), np.array([0]))
    pred = Boxes(np.array([[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0, 9.2]]), np.array([0, 0]), np.array([0.5, 0.9]))
    correct = match_predictions(pred, gt)
    # IoU 1,0 e 0,92: até 0,90 a anotação fica com a mais confiante; em 0,95 só a caixa exata alcança.
    assert correct[1].tolist() == [True] * 9 + [False]
    assert correct[0].tolist() == [False] * 9 + [True]


def test_result_does_not_depend_on_the_order_of_detections():
    # Quatro detecções disputam cada anotação, como as caixas repetidas de um detector sem NMS.
    rng = np.random.default_rng(0)
    corners = rng.uniform(0, 100, size=(5, 2))
    gt = Boxes(np.hstack([corners, corners + 20.0]), np.array([0, 0, 1, 1, 1]))
    pred = Boxes(np.repeat(gt.xyxy, 4, axis=0) + rng.normal(0, 1.5, size=(20, 4)), np.repeat(gt.cls, 4),
                 rng.uniform(size=20))
    perm = rng.permutation(20)
    shuffled = Boxes(pred.xyxy[perm], pred.cls[perm], pred.conf[perm])
    np.testing.assert_array_equal(match_predictions(shuffled, gt), match_predictions(pred, gt)[perm])


def test_iou_decides_in_which_thresholds_a_detection_is_correct():
    gt = Boxes(np.array([[0.0, 0.0, 10.0, 10.0]]), np.array([1]))
    pred = Boxes(np.array([[0.0, 0.0, 10.0, 7.0]]), np.array([1]), np.array([0.8]))  # IoU 0,7
    assert match_predictions(pred, gt)[0].tolist() == [True] * 5 + [False] * 5


def test_other_class_never_matches():
    gt = Boxes(np.array([[0.0, 0.0, 10.0, 10.0]]), np.array([1]))
    pred = Boxes(np.array([[0.0, 0.0, 10.0, 10.0]]), np.array([2]), np.array([0.8]))
    assert not match_predictions(pred, gt).any()


def test_perfect_detections_give_ap_one_and_missing_class_gives_nan():
    gt = Boxes(np.array([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]]), np.array([0, 1]))
    pred = Boxes(gt.xyxy.copy(), gt.cls.copy(), np.array([0.9, 0.8]))
    table = average_precision([(pred, gt)], num_classes=3)
    np.testing.assert_allclose(table[:2], 1.0, atol=0.01)
    assert np.isnan(table[2]).all()


def test_bootstrap_is_reproducible_and_paired():
    gt = Boxes(np.array([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]]), np.array([0, 0]))
    good = Boxes(gt.xyxy.copy(), gt.cls.copy(), np.array([0.9, 0.8]))
    bad = Boxes(gt.xyxy + 4.0, gt.cls.copy(), np.array([0.9, 0.8]))
    images = {"bom": MatchedImages.from_pairs([(good, gt)] * 5), "ruim": MatchedImages.from_pairs([(bad, gt)] * 5)}
    first = bootstrap_ap(images, num_classes=1, rounds=20, seed=3)
    second = bootstrap_ap(images, num_classes=1, rounds=20, seed=3)
    np.testing.assert_array_equal(first["bom"], second["bom"])
    assert first["bom"].shape == (20, 1, 2)
    # Mesmos sorteios para os dois: o detector exato ganha em todos.
    assert (first["bom"][:, 0, 1] > first["ruim"][:, 0, 1]).all()
