from src.pipeline.export import export_document, read_back

PAGE = {"page_id": "t", "source_image": "x.png", "model": "test", "lines": [
    {"line_id": "L001", "bbox": [0, 0, 1, 1], "original_text": "казакстан тарихы", "corrected_text": "қазақстан тарихы",
     "confidence": 0.7, "changes": [{"word_index": 0, "original": "казакстан", "corrected": "қазақстан",
                                     "source": "ngram", "reason": "r"}], "doubtful": [], "confirmed_by": "auto"},
    {"line_id": "L002", "bbox": [0, 2, 1, 3], "original_text": "2000м", "corrected_text": "2000м", "confidence": 0.9,
     "changes": [], "doubtful": [], "confirmed_by": "user"}]}


def test_export_all_formats_roundtrip(tmp_path):
    for fmt in ("txt", "json", "docx"):
        p = export_document(PAGE, fmt, tmp_path)
        assert p.exists() and p.stat().st_size > 0
        assert read_back(p) == ["қазақстан тарихы", "2000м"], fmt
