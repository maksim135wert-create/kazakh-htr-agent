from src.eval.metrics import cer, cer_one, iou, match_lines, order_correct, segmentation_scores, wer


def test_cer_basic():
    assert cer(["абв"], ["абв"]) == 0
    assert cer(["абв"], ["абг"]) == 1 / 3
    assert cer(["ab", "cd"], ["ab", "c"]) == 1 / 4      # корпусный CER: сумма правок / сумма длин


def test_wer_basic():
    assert wer(["бір екі үш"], ["бір екі үш"]) == 0
    assert abs(wer(["бір екі үш"], ["бір ики үш"]) - 1 / 3) < 1e-9


def test_cer_one_empty_ref():
    assert cer_one("", "а") == 1.0


def test_iou_and_matching():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0
    gt = [(0, 0, 100, 20), (0, 30, 100, 50)]
    pred = [(0, 31, 100, 50), (0, 1, 100, 20)]
    m = match_lines(gt, pred)
    assert [(g, p) for g, p, _ in m] == [(0, 1), (1, 0)]
    assert not order_correct(m)          # порядок чтения перепутан
    s = segmentation_scores(gt, pred[::-1])
    assert s["all_found"] and s["order_ok"] and s["recall"] == 1
