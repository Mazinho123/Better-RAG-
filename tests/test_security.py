import pytest

from api.routes.ingest import safe_filename
from layer1_data.url_guard import UnsafeURLError, validate_url


@pytest.mark.parametrize("name,expected", [
    ("report.pdf", "report.pdf"),
    ("../../etc/passwd.txt", "passwd.txt"),
    ("..\\..\\windows\\evil.pdf", "evil.pdf"),
    ("/abs/path/notes.md", "notes.md"),
    ("we!rd$name?.txt", "we_rd_name_.txt"),
])
def test_safe_filename_strips_directories(name, expected):
    assert safe_filename(name) == expected


@pytest.mark.parametrize("name", ["", "..", "../", "...."])
def test_safe_filename_rejects_empty(name):
    with pytest.raises(ValueError):
        safe_filename(name)


@pytest.mark.parametrize("url", [
    "http://127.0.0.1/admin",
    "http://localhost:8000/api/documents",
    "http://169.254.169.254/latest/meta-data/",
    "http://10.0.0.5/",
    "http://192.168.1.1/",
    "http://[::1]/",
    "http://[::ffff:127.0.0.1]/",
    "file:///etc/passwd",
    "ftp://example.com/x",
    "http://user:pw@example.com/",
])
def test_url_guard_blocks_unsafe_targets(url):
    with pytest.raises(UnsafeURLError):
        validate_url(url)


def test_url_guard_allows_public_ip_literal():
    assert validate_url("https://8.8.8.8/") == "https://8.8.8.8/"
