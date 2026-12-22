from samleng.prosody import kind, phrases, plan


def test_phrases_keep_punctuation():
    assert phrases("ត្រូវហើយ ! ពូកែណាស់ ! ចុះប្រាំបូកបីស្មើប៉ុន្មាន ?") == [
        "ត្រូវហើយ !",
        "ពូកែណាស់ !",
        "ចុះប្រាំបូកបីស្មើប៉ុន្មាន ?",
    ]
    assert phrases("មួយ, ពីរ… ប្អូនបន្តទៀតមើល !") == ["មួយ, ពីរ…", "ប្អូនបន្តទៀតមើល !"]


def test_kinds():
    assert kind("ចាស !") == "praise"
    assert kind("អ្នកគ្រូកំពុងតែរង់ចាំជួយប្អូនធ្វើកិច្ចការផ្ទះហ្នឹងណា !") == "encourage"
    assert kind("តើប្អូនមានអីត្រូវជួយទេ ?") == "yes_no"
    assert kind("ចឹងវាទៅជាសែសិបបីត្រូវអត់ ?") == "yes_no"
    assert kind("តើម្ភៃបូកសាមសិបស្មើប៉ុន្មាន ?") == "wh"
    assert kind("មិនទាន់ត្រូវទេកូន ។") == "comfort"
    assert kind("អ្នកគ្រូនៅទីនេះ ។") == "statement"


def test_plan_speeds():
    p = plan("ចាស ! តើម្ភៃបូកសាមសិបស្មើប៉ុន្មាន ?")
    assert [d.kind for _, d in p] == ["praise", "wh"]
    assert p[0][1].length_scale < p[1][1].length_scale


def test_load_styles(tmp_path):
    from samleng.prosody import STYLES, load_styles

    f = tmp_path / "s.json"
    f.write_text('{"wh": {"length_scale": 1.1}, "statement": {"end_lift": 1.5}}')
    s = load_styles(f)
    assert s["wh"].length_scale == 1.1
    assert s["statement"].end_lift == 1.5
    assert s["praise"] == STYLES["praise"]
    assert all(d.end_lift == 0.0 for d in STYLES.values())


def test_praise_glued_to_question():
    assert phrases("ពូកែណាស់តើប្រាំបួនបូកបួនស្មើប៉ុន្មាន ?") == [
        "ពូកែណាស់ !",
        "តើប្រាំបួនបូកបួនស្មើប៉ុន្មាន ?",
    ]
    assert phrases("យើងចាប់ផ្តើមរាប់ ។") == ["យើងចាប់ផ្តើមរាប់ ។"]
    assert phrases("ប្អូនដឹងទេតើ ?") == ["ប្អូនដឹងទេតើ ?"]


def test_sums_are_slower():
    p = plan("ពាក់កណ្តាលហើយ ! ពីរបូកមួយស្មើបី ។")
    assert p[0][1].length_scale == 1.0
    assert p[1][1].length_scale == 1.25


def test_praise_in_a_row_is_one_phrase():
    p = plan("ត្រូវហើយ ! ពូកែណាស់ ! អញ្ចឹងប្អូនយកចម្លើយទាំងពីរហ្នឹងបូកចូលគ្នាទៅ ?")
    assert p[0][0] == "ត្រូវហើយ ! ពូកែណាស់ !"
    assert len(p) == 2


def test_final_tae_is_not_split():
    assert phrases("ចាសបានតើកូន !") == ["ចាសបានតើកូន !"]
    assert phrases("ចាសបានតើ ! តោះយើងរាប់ !") == ["ចាសបានតើ !", "តោះយើងរាប់ !"]
    assert phrases("ចាសអ្នកគ្រូញ៉ាំបាយហើយតើ ?") == ["ចាសអ្នកគ្រូញ៉ាំបាយហើយតើ ?"]


def test_particles_decide_the_kind():
    assert kind("ប្អូនសាកអានតាមអ្នកគ្រូមើល៎ ?") == "encourage"
    assert kind("អញ្ចឹងប្អូនយកចម្លើយទាំងពីរហ្នឹងបូកចូលគ្នាទៅ ?") == "encourage"
    assert kind("ប្អូនបន្តទៀតមើល !") == "encourage"
    assert kind("ចុះកូនវិញបានញ៉ាំអីនៅ ?") == "yes_no"
    assert kind("ចុះម្ភៃបូកសាមសិបវិញ ?") == "wh"
    assert kind("ប្អូនសាកអានតាមអ្នកគ្រូម្ដងទៀត ?") == "encourage"
    assert kind("មិនមែនទេកូន !") == "comfort"
    assert kind("ខុសបន្តិចហើយកូន ។") == "comfort"
    assert kind("ជិតត្រូវហើយ !") == "comfort"
    assert kind("កូនអានបានត្រឹមត្រូវហើយ ។") == "praise"
    assert kind("កុំភ្លេចត្រាមួយទៅខ្ទង់ដប់ណា ។") == "encourage"
    assert kind("យើងធ្វើមួយទៀតណា៎ ?") == "encourage"
    assert kind("កូនឆ្លើយបានត្រឹមត្រូវហើយ !") == "praise"
    assert kind("ប្អូនរាប់បានត្រឹមត្រូវទាំងអស់ !") == "praise"
    assert kind("ពូកែណាស់ !") == "praise"
    assert kind("កូនទៅណា ?") == "wh"


def test_a_question_mark_beats_comfort():
    assert kind("មិនប្រាកដថាជាការបោកប្រាស់ឬអត់?") == "yes_no"
    assert kind("កូនខុសត្រង់ណា ?") == "wh"
    assert kind("មិនអីទេកូន !") == "comfort"


def test_a_warning_is_not_praise():
    assert kind("ប្រយ័ត្ន !") == "statement"
    assert kind("ប្រយ័ត្នគេបោកប្រាស់ !") == "praise"


def test_breaths_inside_long_sentences():
    from samleng.prosody import breaths

    assert breaths("ចុះបើកូនបូកលេខត្រាមួយទៀតតើបានប៉ុន្មាន ?") == [
        "ចុះបើកូនបូកលេខត្រាមួយទៀត",
        "តើបានប៉ុន្មាន ?",
    ]
    assert breaths("កូនសរសេរលេខបីនៅខ្ទង់រាយហើយត្រាមួយនៅលើខ្ទង់ដប់ណា ។") == [
        "កូនសរសេរលេខបីនៅខ្ទង់រាយ",
        "ហើយត្រាមួយនៅលើខ្ទង់ដប់ណា ។",
    ]
    assert breaths("មិនទាន់ត្រូវទេកូន ។") == ["មិនទាន់ត្រូវទេកូន ។"]
    assert breaths("កូនអានបានត្រូវហើយកូន ។") == ["កូនអានបានត្រូវហើយកូន ។"]
    assert breaths("ចាសបានតើកូន !") == ["ចាសបានតើកូន !"]
    p = plan("ចុះបើកូនបូកលេខត្រាមួយទៀតតើបានប៉ុន្មាន ?")
    assert p[0][1].pause_after == 0.1 and p[1][1].kind == "wh"


def test_style_tag_never_in_our_text():
    import json
    from pathlib import Path

    from samleng.prosody import STYLE_TAGS, style_tag

    assert style_tag("ក !", None) == "ក !"
    assert style_tag("ក !", "lively") == "\u17d9ក !\u17d9"
    tags = set(STYLE_TAGS.values())
    rows = (
        Path("bench/khmertts_bench_v1.jsonl").read_text(encoding="utf-8").splitlines()
    )
    texts = [json.loads(r)["text"] for r in rows if r.strip()]
    texts += [
        t for f in Path("texts").glob("*.txt") for t in f.read_text().splitlines()
    ]
    assert texts and not any(c in t for t in texts for c in tags)
