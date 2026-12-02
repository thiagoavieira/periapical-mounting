"""The released files carry no paths, host names or file names."""
import re

from periapical_mounting.paths import results_dir

SUSPECT = re.compile(r"(/hom" r"e/|/mnt/|[A-Za-z]:\\|\.jpg|\.png|Paciente|@|\.edu|\.br\b)", re.I)


def test_no_identifying_strings_in_results():
    for path in results_dir().rglob("*"):
        if path.is_file() and path.suffix in {".csv", ".json", ".txt"}:
            for line in path.read_text(errors="ignore").splitlines():
                assert not SUSPECT.search(line), f"{path}: {line[:80]}"
