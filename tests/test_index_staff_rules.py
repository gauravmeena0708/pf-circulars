import csv

from scripts import index_staff_rules as tool

ROWS = [
    ('Manuals and rules', 'APFC', 'https://www.epfo.gov.in/wp-content/uploads/2025/11/RR_APFC.pdf'),
    ('Manuals and rules', 'Director (Vigilance)', 'https://www.epfo.gov.in/wp-content/uploads/2025/11/RR_DIR(Vig).pdf'),
    ('Manuals and rules', 'Joint Director (IS) Amendment (2018)', 'https://x.in/2025/11/Amended_2018.pdf'),
    ('Manuals and rules', 'Director (IS) Amendment (2018)', 'https://x.in/2025/11/Amended_2018.pdf'),
    (
        'Manuals and rules',
        'Manual for Procurement of Goods',
        'https://x.in/2025/08/Quarter_Allotment_Rules_English.pdf',
    ),
    ('Manuals and rules', 'Senior Hindi Translator', 'https://x.in/2025/11/APAR_SrHindiTranslator.pdf'),
    (
        'Manuals and rules',
        'Manual for Procurement of Works',
        'https://x.in/2025/08/Manual_for_Procurement_of_Works.pdf',
    ),
    ('Annual reports', 'Annual report', 'https://x.in/2025/08/RR_Report.pdf'),
]
RULE = (
    '1. Short title and commencement. These regulations may be called the Employees Provident Fund Organisation, '
    'Assistant Provident Fund Commissioner Recruitment Regulations. 2. Number of posts, classification and level '
    'in the pay matrix shall be as specified in columns 2 to 4 of the Schedule annexed to these regulations.'
)


def _inventory(tmp_path):
    path = tmp_path / 'sources.csv'
    with open(path, 'w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.writer(handle)
        writer.writerow(['Proposed repo', 'Collection', 'Record', 'Source', 'Review note'])
        for collection, record, url in ROWS:
            writer.writerow(['pf-library', collection, record, url, 'Listing only'])
    return path


def test_rules_and_regulations_are_taken_and_forms_and_procurement_left_out(tmp_path):
    found = {s['url'].rsplit('/', 1)[-1]: s for s in tool.sources(_inventory(tmp_path))}
    assert set(found) == {'RR_APFC.pdf', 'RR_DIR(Vig).pdf', 'Amended_2018.pdf', 'Quarter_Allotment_Rules_English.pdf'}
    assert found['RR_APFC.pdf']['title'] == 'EPFO Recruitment Rules: APFC'
    assert found['RR_DIR(Vig).pdf']['file'] == 'RR_DIR_Vig.pdf'


def test_a_file_shared_by_four_posts_is_read_once_under_all_their_names(tmp_path):
    found = [s for s in tool.sources(_inventory(tmp_path)) if s['url'].endswith('Amended_2018.pdf')]
    assert len(found) == 1
    assert 'Director, Joint Director, Deputy Director and Assistant Director (IS)' in found[0]['title']


def test_shifted_inventory_titles_are_replaced_by_the_documents_own(tmp_path):
    found = [s for s in tool.sources(_inventory(tmp_path)) if 'Quarter' in s['url']]
    assert 'Allotment of Residences' in found[0]['title'] and 'Procurement' not in found[0]['title']


def test_passages_carry_the_page_link_and_hash(tmp_path):
    path = tmp_path / 'RR_APFC.pdf'
    path.write_bytes(b'%PDF-1.4 test')
    source = {'url': 'https://www.epfo.gov.in/wp-content/uploads/2025/11/RR_APFC.pdf', 'file': 'RR_APFC.pdf'}
    source['title'] = 'EPFO Recruitment Rules: APFC'
    added, counts = tool.passages(source, path, [(2, RULE, 'native_text'), (3, '12 34 56', 'ocr_text')], set())
    assert counts['passages'] == 1 and counts['chunks_too_short'] == 1
    text, meta = added[0]
    assert text.startswith('EPFO Recruitment Rules: APFC\n1. Short title')
    assert meta['page_number'] == 2 and meta['page_provenance'] == 'physical_pdf_page'
    assert meta['english_pdf_link'] == source['url'] and meta['date'] == ''
    assert len(meta['sha256']) == 64 and meta['doc_type'] == 'staff_rules'


def test_a_failed_address_is_reported_not_raised(tmp_path, monkeypatch):
    class Response:
        status_code = 404
        content = b'<html>Not found</html>'

    monkeypatch.setattr('requests.get', lambda *args, **kwargs: Response())
    assert tool.fetch({'url': 'https://x.in/RR_X.pdf', 'file': 'RR_X.pdf'}, tmp_path) is None
