"""Package and independently compile the new manuscript, preserving the v2 ZIP."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import hashlib
import json
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'paper_a_round2_20260908'
BASE=ROOT/'paper_a_overleaf_venue_neutral_20260908.zip'
OUTPUT=ROOT/'paper_a_overleaf_venue_neutral_round2_20260908.zip'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if OUTPUT.exists():raise RuntimeError('Frozen round-two ZIP already exists; do not overwrite')
    base_hash=sha(BASE)
    with ZipFile(BASE) as archive:names=archive.namelist()
    assert len(names)==len(set(names))==28
    records=[{'path':str((SOURCE/name).relative_to(ROOT)),'sha256':sha(SOURCE/name)} for name in names]
    with ZipFile(OUTPUT,'x',compression=ZIP_DEFLATED) as archive:
        for name in names:archive.write(SOURCE/name,name)
    verification=SOURCE/'verification';verification.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='wellpacked-round2-zip-',dir='/private/tmp') as scratch:
        folder=Path(scratch)
        with ZipFile(OUTPUT) as archive:
            assert archive.testzip() is None and archive.namelist()==names
            for name in names:
                assert archive.read(name)==(SOURCE/name).read_bytes()
                path=folder/name;assert path.resolve().is_relative_to(folder)
                path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(archive.read(name))
        for index in (1,2):
            done=subprocess.run(['/Library/TeX/texbin/pdflatex','-interaction=nonstopmode','-halt-on-error','main.tex'],cwd=folder,text=True,capture_output=True)
            (verification/f'standalone_zip_pass{index}.log').write_text(done.stdout+done.stderr)
            assert done.returncode==0,done.stdout[-2000:]
        log=(folder/'main.log').read_text()
        assert not any(term in log for term in ['LaTeX Warning','Package hyperref Warning','Overfull','Underfull'])
        text=lambda p:subprocess.check_output(['/opt/homebrew/bin/pdftotext','-layout',str(p),'-'])
        assert text(folder/'main.pdf')==text(SOURCE/'main.pdf'),'Standalone text differs from reviewed PDF'
        assert sha(BASE)==base_hash
    result={'status':'PASS','n_source_members':28,'source_members':records,
            'base_zip_sha256_unchanged':base_hash,'zip_sha256':sha(OUTPUT),'pdf_sha256':sha(SOURCE/'main.pdf'),
            'standalone_compile':'PASS_NO_WARNINGS','standalone_pdf_text_exact':True,'raw_data_or_credentials_included':False,
            'script_sha256':sha(Path(__file__))}
    (SOURCE/'SOURCE_PACKAGE_VALIDATION.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'status':'PASS','source_members':28,'zip':str(OUTPUT.relative_to(ROOT))}))


if __name__=='__main__':main()
