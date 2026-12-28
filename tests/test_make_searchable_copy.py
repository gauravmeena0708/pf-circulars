import sqlite3

import pytest

from scripts import make_searchable_copy as m


def _index(path):
    db = sqlite3.connect(path)
    db.execute(
        'create table documents (id integer primary key, rel_path text, lang text, total_pages int, '
        'text_pages int, error text)'
    )
    db.execute('create table pages (doc_id text, method text, conf real)')
    rows = [
        (1, 'Circulars/a.pdf', 'en', 2, 0, None),  # scanned
        (2, 'Circulars/b.pdf', 'hi', 3, 1, None),  # partly scanned
        (3, 'Circulars/c.pdf', 'en', 4, 4, None),  # has text: no OCR
        (4, 'Circulars/d.pdf', 'en', 1, 0, 'broken'),  # unreadable: skipped
    ]
    db.executemany('insert into documents values (?,?,?,?,?,?)', rows)
    db.executemany(
        'insert into pages values (?,?,?)', [('1', 'ocr_eng', 50.0), ('1', 'ocr_eng', 70.0), ('2', 'text', None)]
    )
    db.commit()
    db.close()


def test_readable_pdfs_are_converted_and_scanned_only_narrows_them(tmp_path):
    _index(tmp_path / 'i.sqlite')
    # By default every readable PDF is considered: a page with some text can still hold a scanned image.
    assert [r[0] for r in m.scanned_documents(tmp_path / 'i.sqlite', scanned_only=False)] == [
        'Circulars/a.pdf',
        'Circulars/b.pdf',
        'Circulars/c.pdf',
    ]
    rows = m.scanned_documents(tmp_path / 'i.sqlite')
    assert [r[0] for r in rows] == ['Circulars/a.pdf', 'Circulars/b.pdf']
    assert rows[0][4] == 60.0 and rows[1][4] is None
    groups = dict((r[0], g) for g, r in m.pilot_sample(rows, 10))
    assert groups['Circulars/a.pdf'] in {'english_scan', 'poor_scan'} and groups['Circulars/b.pdf'] == 'partly_scanned'


def test_hindi_files_always_read_hindi_and_english():
    assert m.languages('hi', 'eng') == 'eng+hin'
    assert m.languages('en', 'eng+hin') == 'eng+hin'


def test_the_copy_is_never_written_inside_the_mirror(tmp_path):
    with pytest.raises(SystemExit):
        m.main(['--root', str(tmp_path), '--output', str(tmp_path / 'inside')])


def test_copy_rest_fills_in_failed_files_but_not_waiting_ones(tmp_path):
    root, output = tmp_path / 'mirror', tmp_path / 'copy'
    for name in ('a', 'b', 'c', 'd'):
        (root / 'Circulars').mkdir(parents=True, exist_ok=True)
        (root / 'Circulars' / f'{name}.pdf').write_bytes(b'%PDF ' + name.encode())
    _index(root / 'i.sqlite')
    output.mkdir()
    # a failed and stays failed; b failed, then converted on a later run; c waits for the run (every readable
    # file is converted); d cannot be read, so it is copied as it is.
    log = ['{"file": "Circulars/a.pdf", "status": "error_2"}', '{"file": "Circulars/b.pdf", "status": "timeout"}']
    log.append('{"file": "Circulars/b.pdf", "status": "ok"}')
    (output / m.LOG).write_text('\n'.join(log) + '\n', encoding='utf-8')
    assert m.failed_files(output) == {'Circulars/a.pdf'}
    m.copy_rest(root, output, root / 'i.sqlite')
    assert (output / 'Circulars/a.pdf').read_bytes() == b'%PDF a'  # the original, unchanged
    assert not (output / 'Circulars/b.pdf').exists()  # left to the conversion run
    assert not (output / 'Circulars/c.pdf').exists()
    assert (output / 'Circulars/d.pdf').read_bytes() == b'%PDF d'


def test_a_signed_file_is_copied_unchanged(tmp_path, monkeypatch):
    source, target = tmp_path / 's.pdf', tmp_path / 'out' / 's.pdf'
    source.write_bytes(b'%PDF signed')

    class Done:
        returncode, stderr = (
            2,
            'DigitalSignatureError: Input PDF has a digital signature. OCR would alter the document,\ninvalidating the signature.',
        )

    monkeypatch.setattr(m.subprocess, 'run', lambda *a, **k: Done())
    assert m._convert(source, target, 'eng', 60) == ('copied_signed', '')
    assert target.read_bytes() == b'%PDF signed'
