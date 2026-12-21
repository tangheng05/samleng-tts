import hashlib
import json

from samleng.km_native import Native


def test_native_keeps_draft_without_key(tmp_path):
    n = Native(tmp_path / "c.json", None)
    assert n({"text": "Hi"}, {"text": "សួស្ដី"}) == {"text": "សួស្ដី"}
    assert not (tmp_path / "c.json").exists()


def test_native_uses_cache(tmp_path):
    h = hashlib.sha256(
        json.dumps(
            [{"text": "Hi"}, {"text": "ក"}], ensure_ascii=False, sort_keys=True
        ).encode()
    ).hexdigest()
    (tmp_path / "c.json").write_text(json.dumps({h: {"text": "ខ"}}))
    assert Native(tmp_path / "c.json", None)({"text": "Hi"}, {"text": "ក"}) == {
        "text": "ខ"
    }
