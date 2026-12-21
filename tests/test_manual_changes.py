from scripts.manual_changes import later_changes


def _policy(pid, docs, rels):
    return {"id": pid, "documents": docs, "relationships": rels}


def test_manual_circulars_are_matched_by_date_and_number_and_report_only_checked_changes():
    manual = {
        "1": {"date_iso": "2021-02-12", "ref_no": "HO No. WSU/KYC/Correction/2874"},
        "2": {"date_iso": "2017-09-22", "ref_no": "HO No. Budget/46/2016-17/2017-18/C.Pool"},
        "3": {"date_iso": "2020-01-01", "ref_no": "No. 555"},
    }
    docs = [
        {"id": "old", "issued_on": "2021-02-12", "circular_no": "WSU/KYC/Correction process/2874", "title": "Old"},
        {"id": "new", "issued_on": "2023-08-22", "circular_no": "WSU/9", "title": "New SOP"},
        {"id": "da", "issued_on": "2017-09-22", "circular_no": "Budget/2017-18/DA", "title": "DA"},
        {"id": "da2", "issued_on": "2018-03-19", "circular_no": "Budget/DA/2018", "title": "DA 2"},
        {"id": "c", "issued_on": "2020-01-01", "circular_no": "No. 555", "title": "C"},
        {"id": "c2", "issued_on": "2021-01-01", "circular_no": "No. 556", "title": "C2"},
    ]
    rels = [
        {"source": "new", "target": "old", "type": "supersedes", "verification": "source_checked", "scope": "All"},
        {"source": "da2", "target": "da", "type": "partially_modifies", "verification": "source_checked"},
        {"source": "c2", "target": "c", "type": "supersedes", "verification": "unresolved"},
        {"source": "c2", "target": "c", "type": "references", "verification": "source_checked"},
    ]
    # The same circular and relationship held in two collections is reported once.
    found = later_changes(manual, [_policy("jd", docs, rels), _policy("aadhaar", docs[:2], rels[:1])])
    assert list(found) == ["1"]
    assert found["1"] == [
        {
            "type": "supersedes",
            "issued_on": "2023-08-22",
            "title": "New SOP",
            "scope": "All",
            "policy": "jd",
            "document": "new",
            "matched_document": "old",
        }
    ]
    # "2" shares only years with the DA circular; "3" has only an unresolved or reference link.
