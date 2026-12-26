"""Tests for loading the raw CSV."""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data_processing import load_data  # noqa: E402

NAME = "Hon 2090 \u201cPillow Soft\u201d Series Chair"


def _write_cp1252():
    path = Path(tempfile.mkdtemp()) / "mini.csv"
    path.write_bytes(f"Product Name,Sales\n\"{NAME}\",10.5\n".encode("cp1252"))
    return path


def test_curly_quotes_survive_loading():
    df = load_data(_write_cp1252())
    assert df.loc[0, "Product Name"] == NAME


def test_no_control_characters_in_text():
    df = load_data(_write_cp1252())
    text = "".join(df["Product Name"])
    assert not any(0x80 <= ord(c) <= 0x9F for c in text)


def test_other_encoding_can_be_requested():
    path = Path(tempfile.mkdtemp()) / "u.csv"
    path.write_text("Product Name,Sales\n\u00e9clair,1\n", encoding="utf-8")
    assert load_data(path, encoding="utf-8").loc[0, "Product Name"] == "\u00e9clair"
