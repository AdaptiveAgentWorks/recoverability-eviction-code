"""Package only the compiled paper's local LaTeX dependencies for Overleaf."""
from __future__ import annotations
import hashlib
import json
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / 'paper_a'
OUTPUT = ROOT / 'paper_a_overleaf_venue_neutral_20260908.zip'


def main() -> None:
    sources: dict[str, bytes] = {}

    def add(name: str) -> None:
        path = (PAPER / name).resolve()
        if not path.is_relative_to(PAPER):
            raise ValueError(f'Non-paper dependency: {name}')
        name = str(path.relative_to(PAPER))
        if name in sources:
            return
        sources[name] = path.read_bytes()
        if path.suffix == '.tex':
            text = sources[name].decode()
            for child in re.findall(r'\\input\{([^}]+)\}', text):
                add(child if child.endswith('.tex') else child + '.tex')
            for child in re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}', text):
                add(child)
            for child in re.findall(r'\\bibliography\{([^}]+)\}', text):
                for bib in child.split(','):
                    add(bib + '.bib')

    add('main.tex')
    add('main.bbl')
    sources['README_OVERLEAF.md'] = (
        '# Paper A — revision 2026-09-08\n\n'
        'Set main.tex as the main document and choose pdfLaTeX. '
        'This is a venue-neutral draft; no official venue style has been selected.\n\n'
        'Numeric macros and tables are generated from the local, versioned evidence. '
        'The primary matrix uses co-check; judge-only is reported separately. '
        'The appendix documents historical execution gaps and post-hoc analyses. '
        'This package contains typesetting dependencies only, not raw data, caches, or API credentials.\n'
    ).encode()
    with zipfile.ZipFile(OUTPUT, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in sorted(sources.items()):
            info = zipfile.ZipInfo(name, date_time=(2026, 9, 8, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, content)
    with zipfile.ZipFile(OUTPUT) as archive:
        assert archive.testzip() is None
        assert set(archive.namelist()) == set(sources)
        assert all(archive.read(name) == content for name, content in sources.items())
    report = {'package': str(OUTPUT.relative_to(ROOT)), 'n_files': len(sources),
              'sha256': hashlib.sha256(OUTPUT.read_bytes()).hexdigest(),
              'files': [{'path': name, 'sha256': hashlib.sha256(content).hexdigest()}
                        for name, content in sorted(sources.items())],
              'validation': 'All recursive input/graphics/bibliography dependencies included; zip contents match source bytes.'}
    (PAPER / 'SOURCE_PACKAGE_2026-09-08.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'files'}))


if __name__ == '__main__':
    main()
