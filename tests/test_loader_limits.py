"""Tests for the upload row and column limits in data/loader.py."""

from data import loader


class FakeUpload:
    """Stands in for Streamlit's UploadedFile."""

    def __init__(self, data: bytes) -> None:
        self._data = data

    def getvalue(self) -> bytes:
        return self._data


def test_row_limit_is_enforced(monkeypatch):
    monkeypatch.setattr(loader, "MAX_ROWS_PER_FILE", 5)
    csv = "a,b\n" + "\n".join(f"{i},{i}" for i in range(10))
    datasets, errors, _ = loader.load_uploaded_csvs({"facilities": FakeUpload(csv.encode())})
    assert datasets == {}
    assert any("row limit" in e for e in errors)


def test_column_limit_is_enforced(monkeypatch):
    monkeypatch.setattr(loader, "MAX_COLUMNS_PER_FILE", 2)
    csv = "a,b,c\n1,2,3\n"
    datasets, errors, _ = loader.load_uploaded_csvs({"facilities": FakeUpload(csv.encode())})
    assert datasets == {}
    assert any("column limit" in e for e in errors)
