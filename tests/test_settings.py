from trackincam.settings import AppSettings


def test_roundtrip(tmp_path):
    path = tmp_path / "settings.json"
    s = AppSettings(camera="rtsp://cam1", margin=2.0, alpha=0.5,
                    out_width=1920, out_height=1080, fps=25)
    s.save(path)
    loaded = AppSettings.load(path)
    assert loaded == s


def test_load_missing_file_returns_defaults(tmp_path):
    loaded = AppSettings.load(tmp_path / "nope.json")
    assert loaded == AppSettings()


def test_load_corrupted_file_returns_defaults(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text("{절반만 저장된 json", encoding="utf-8")
    loaded = AppSettings.load(path)
    assert loaded == AppSettings()


def test_load_ignores_unknown_keys(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text('{"margin": 1.8, "removed_option": true}', encoding="utf-8")
    loaded = AppSettings.load(path)
    assert loaded.margin == 1.8  # 알려진 키만 반영


def test_load_wrong_shape_json_returns_defaults(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text("[1, 2]", encoding="utf-8")  # 유효한 JSON이지만 dict가 아님
    assert AppSettings.load(path) == AppSettings()


def test_load_ignores_wrong_typed_values(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text('{"margin": "abc", "fps": true, "alpha": 2, "camera": "1"}',
                    encoding="utf-8")
    loaded = AppSettings.load(path)
    assert loaded.margin == AppSettings().margin  # 문자열 → 기본값
    assert loaded.fps == AppSettings().fps        # bool은 숫자 필드에 안 받음
    assert loaded.alpha == 2.0                    # JSON 정수 → float 허용
    assert loaded.camera == "1"                   # 올바른 타입은 반영
