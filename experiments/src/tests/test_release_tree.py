import re
from pathlib import Path


PROJECT = Path(__file__).parents[1]
SOURCE_SUFFIXES = {".py", ".toml", ".yml", ".yaml", ".sh", ".md"}
FORBIDDEN = re.compile(
    r"/data\d+/|/datanfs\d*/|/home/[^\s]+|sk-[A-Za-z0-9_-]{10,}|hf_[A-Za-z0-9]{10,}"
)


def test_release_sources_contain_no_private_paths_or_keys():
    violations = []
    for path in PROJECT.rglob("*"):
        if not path.is_file() or path.suffix not in SOURCE_SUFFIXES:
            continue
        if path == Path(__file__) or path.name == "check_release.sh":
            continue
        if "__pycache__" in path.parts:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if FORBIDDEN.search(text):
            violations.append(str(path.relative_to(PROJECT)))
    assert not violations, violations
