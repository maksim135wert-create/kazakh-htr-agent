import numpy as np

from src.pipeline.detect import TextRegion
from src.pipeline.segment_lines import filter_boxes, group_boxes_into_lines, lines_in_reading_order, segment_lines

CFG = {"method": "merge_boxes", "line_overlap": 0.5, "pad": 4}


def test_words_grouped_into_lines_in_reading_order():
    boxes = [(300, 105, 400, 140), (10, 100, 120, 140), (150, 102, 280, 138),   # строка 1 (вперемешку)
             (12, 200, 200, 240), (220, 205, 330, 238)]                          # строка 2
    lines = lines_in_reading_order(boxes)
    assert len(lines) == 2
    assert [b[0] for b in lines[0]] == [10, 150, 300]
    assert [b[0] for b in lines[1]] == [12, 220]


def test_slanted_line_not_merged_with_next():
    # наклонная строка: каждое следующее слово ниже на 15 px; следующая строка на 100 px ниже
    l1 = [(i * 120, 100 + i * 15, i * 120 + 100, 140 + i * 15) for i in range(5)]
    l2 = [(i * 120, 200 + i * 15, i * 120 + 100, 240 + i * 15) for i in range(5)]
    lines = group_boxes_into_lines(l1 + l2)
    assert len(lines) == 2 and all(len(l) == 5 for l in lines)


def test_filter_removes_noise():
    boxes = [(10, 10, 100, 50), (120, 12, 200, 50), (300, 20, 305, 24), (0, 0, 8, 40)]
    kept = filter_boxes(boxes, (500, 500))
    assert (300, 20, 305, 24) not in kept and (0, 0, 8, 40) not in kept and len(kept) == 2


def test_segment_lines_crops():
    gray = np.full((300, 500), 255, np.uint8)
    gray[100:140, 10:200] = 0
    lines = segment_lines(gray, [TextRegion((10, 100, 200, 140), 0.9)], CFG)
    assert len(lines) == 1 and lines[0].line_id == "L001" and lines[0].image.shape[0] >= 40


def test_projection_fallback_without_regions():
    gray = np.full((300, 500), 255, np.uint8)
    gray[50:80, 20:400] = 0
    gray[150:180, 20:300] = 0
    lines = segment_lines(gray, [], CFG)
    assert len(lines) == 2 and lines[0].bbox[1] < lines[1].bbox[1]
