import numpy as np
import pandas as pd
import pytest

from epi.data.fixes import apply_fixes, format_labels, validate_fixes

# Uma pessoa, um capacete e um colete: classe, cx, cy, w, h.
LABELS = np.array([
    [0, 0.50, 0.50, 0.40, 0.80],
    [2, 0.50, 0.15, 0.10, 0.10],
    [3, 0.50, 0.45, 0.30, 0.30],
])


def fix(action: str, class_name: str, box: list[float], stem: str = "img", reason: str = "teste") -> dict:
    return {"stem": stem, "action": action, "class_name": class_name,
            "x0": box[0], "y0": box[1], "x1": box[2], "y1": box[3], "reason": reason}


def test_remove_drops_only_the_matching_annotation():
    fixes = pd.DataFrame([fix("remove", "safety-vest", [0.35, 0.30, 0.65, 0.60])])
    result = apply_fixes(LABELS, fixes)
    np.testing.assert_allclose(result, LABELS[:2])


def test_remove_needs_an_annotation_of_the_same_class():
    # A caixa coincide com o colete, mas a correção diz capacete.
    fixes = pd.DataFrame([fix("remove", "helmet", [0.35, 0.30, 0.65, 0.60])])
    with pytest.raises(ValueError, match="casa com 0"):
        apply_fixes(LABELS, fixes)


def test_add_appends_the_box_in_yolo_format():
    fixes = pd.DataFrame([fix("add", "helmet", [0.80, 0.10, 0.90, 0.30])])
    result = apply_fixes(LABELS, fixes)
    assert len(result) == 4
    np.testing.assert_allclose(result[-1], [2, 0.85, 0.20, 0.10, 0.20])


def test_add_refuses_a_duplicate_of_an_existing_annotation():
    fixes = pd.DataFrame([fix("add", "helmet", [0.45, 0.10, 0.55, 0.20])])
    with pytest.raises(ValueError, match="repete"):
        apply_fixes(LABELS, fixes)


def test_add_refuses_a_duplicate_of_another_addition():
    fixes = pd.DataFrame([fix("add", "helmet", [0.80, 0.10, 0.90, 0.30]),
                          fix("add", "helmet", [0.81, 0.11, 0.90, 0.30])])
    with pytest.raises(ValueError, match="repete"):
        apply_fixes(LABELS, fixes)


def test_replacing_a_box_does_not_depend_on_row_order():
    # Trocar o colete por uma caixa ajustada: o acréscimo vem antes da remoção no CSV.
    fixes = pd.DataFrame([fix("add", "safety-vest", [0.36, 0.31, 0.66, 0.62]),
                          fix("remove", "safety-vest", [0.35, 0.30, 0.65, 0.60])])
    result = apply_fixes(LABELS, fixes)
    np.testing.assert_allclose(result, [*LABELS[:2], [3, 0.51, 0.465, 0.30, 0.31]])


def test_fixes_apply_to_an_image_without_annotations():
    fixes = pd.DataFrame([fix("add", "safety-vest", [0.1, 0.1, 0.3, 0.4])])
    result = apply_fixes(np.zeros((0, 5)), fixes)
    np.testing.assert_allclose(result, [[3, 0.2, 0.25, 0.2, 0.3]])


def test_format_round_trips_through_text():
    text = format_labels(LABELS)
    np.testing.assert_allclose(np.loadtxt(text.splitlines(), ndmin=2), LABELS)
    assert text.endswith("\n") and "\r" not in text


def test_validation_rejects_images_outside_the_allowed_split():
    fixes = pd.DataFrame([fix("remove", "helmet", [0.45, 0.10, 0.55, 0.20], stem="imagem_de_teste")])
    with pytest.raises(ValueError, match="não está entre as imagens permitidas"):
        validate_fixes(fixes, allowed_stems={"img"})


@pytest.mark.parametrize("change, message", [
    ({"action": "move"}, "ação"),
    ({"class_name": "boot"}, "classe"),
    ({"x0": 0.9}, "caixa inválida"),
    ({"y1": 1.2}, "caixa inválida"),
    ({"reason": " "}, "motivo"),
])
def test_validation_rejects_malformed_rows(change, message):
    fixes = pd.DataFrame([{**fix("add", "helmet", [0.1, 0.1, 0.2, 0.2]), **change}])
    with pytest.raises(ValueError, match=message):
        validate_fixes(fixes, allowed_stems={"img"})


def test_validation_rejects_repeated_rows():
    row = fix("add", "helmet", [0.1, 0.1, 0.2, 0.2])
    with pytest.raises(ValueError, match="repetida"):
        validate_fixes(pd.DataFrame([row, row]), allowed_stems={"img"})
