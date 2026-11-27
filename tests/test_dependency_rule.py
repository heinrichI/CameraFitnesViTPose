"""Тест-«сторож» правила зависимости: в домене запрещены внешние миры.

Ходит по файлам app/domain и проверяет, что они НЕ импортируют
torch/cv2/PySide6/serial/onnx и даже не лезут в app.adapters.
"""
import re
import pathlib

DOMAIN_DIR = pathlib.Path(__file__).resolve().parent.parent / "app" / "domain"
FORBIDDEN = ("torch", "cv2", "PySide6", "PyQt", "serial", "onnx", "mmpose",
             "transformers", "numpy")  # numpy тоже: домен на чистой stdlib

IMPORT_RE = re.compile(r"^\s*(?:import|from)\s+([\w.]+)", re.M)


def test_domain_has_no_external_imports():
    offenders = []
    files = sorted(DOMAIN_DIR.glob("*.py"))
    assert files, "app/domain не содержит .py — структура сломана"
    for f in files:
        src = f.read_text(encoding="utf-8")
        for m in IMPORT_RE.finditer(src):
            top = m.group(1).split(".")[0]
            if top in FORBIDDEN:
                offenders.append(f"{f.name}: {m.group(0).strip()}")
    assert not offenders, "В домен залезли внешние импорты:\n" + "\n".join(offenders)


def test_domain_does_not_import_adapters():
    for f in sorted(DOMAIN_DIR.glob("*.py")):
        src = f.read_text(encoding="utf-8")
        assert "app.adapters" not in src, f"{f.name} импортирует adapters (запрещено)"
        assert "from ..adapters" not in src, f"{f.name} импортирует adapters (запрещено)"
        assert "from .adapters" not in src, f"{f.name} импортирует adapters (запрещено)"