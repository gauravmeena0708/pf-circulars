from scripts import resolve_pdf_links as r

CDN = r.CDN + r.MIGRATION_FOLDER


def mirror_with(tmp_path, path, size):
    file = tmp_path / "Circulars" / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(b"x" * size)
    return tmp_path


def test_wordpress_name_drops_brackets_ampersands_and_spaces():
    assert r.wordpress_name("Circular_EDLIPara22(3)_EDLI1976.pdf") == "Circular_EDLIPara223_EDLI1976.pdf"
    assert r.wordpress_name("CircularNotifications_14AC&14B.pdf") == "CircularNotifications_14AC14B.pdf"
    assert r.wordpress_name("TransferPolicy_ Group_CFinal.pdf") == "TransferPolicy_-Group_CFinal.pdf"
    assert r.wordpress_name("Seeding_Correcting AadhaarIn_UAN.PDF") == "Seeding_Correcting-AadhaarIn_UAN.pdf"


def test_only_a_file_of_the_same_size_is_accepted(tmp_path, monkeypatch):
    mirror = mirror_with(tmp_path, "Y2012-2013/HRM_252.pdf", 100)
    # The plain name holds another year's circular; the "-1" upload is ours.
    sizes = {CDN + "HRM_252.pdf": 999, CDN + "HRM_252-1.pdf": 100}
    monkeypatch.setattr(r, "remote_size", lambda url: sizes.get(url))
    assert r.resolve("Y2012-2013/HRM_252.pdf", [], mirror) == (r.MIGRATION_FOLDER + "HRM_252-1.pdf", "migrated")


def test_a_missing_plain_name_ends_the_search(tmp_path, monkeypatch):
    mirror = mirror_with(tmp_path, "Y2009-2010/DEO_13.pdf", 100)
    asked = []
    monkeypatch.setattr(r, "remote_size", lambda url: asked.append(url))
    assert r.resolve("Y2009-2010/DEO_13.pdf", [], mirror) == (None, "not found")
    assert asked == [CDN + "DEO_13.pdf"]


def test_listing_match_is_checked_by_size_and_used_without_a_local_copy(tmp_path, monkeypatch):
    listed = [CDN + "WSU_Covid-1.pdf", CDN + "WSU_Covid.pdf"]
    mirror = mirror_with(tmp_path, "Y2024-2025/WSU_Covid.pdf", 50)
    sizes = {CDN + "WSU_Covid-1.pdf": 49, CDN + "WSU_Covid.pdf": 50}
    monkeypatch.setattr(r, "remote_size", lambda url: sizes.get(url))
    assert r.resolve("Y2024-2025/WSU_Covid.pdf", listed, mirror) == (r.MIGRATION_FOLDER + "WSU_Covid.pdf", "listing")

    monkeypatch.setattr(r, "remote_size", lambda url: (_ for _ in ()).throw(AssertionError("no request")))
    found = r.resolve("Y2024-2025/Other.pdf", [CDN + "Other.pdf"], mirror)
    assert found == (r.MIGRATION_FOLDER + "Other.pdf", "listing, no local copy to compare")
    # Two listed candidates and nothing to compare them with: no guess.
    assert r.resolve("Y2024-2025/Other.pdf", listed, mirror) == (None, "not found")


def test_a_rerun_keeps_links_verified_elsewhere(tmp_path, monkeypatch):
    monkeypatch.setattr(r, "OUTPUT", tmp_path / "links.json")
    r.write_links(
        {"Y1/A.pdf": "https://pmvbry.epfindia.gov.in/wp-content/uploads/2025/09/A.pdf", "Y1/Gone.pdf": "x.pdf"}
    )
    links = r.keep_known({"Y1/B.pdf": "2025/09/B.pdf"}, ["Y1/A.pdf", "Y1/B.pdf"])
    assert links == {
        "Y1/A.pdf": "https://pmvbry.epfindia.gov.in/wp-content/uploads/2025/09/A.pdf",
        "Y1/B.pdf": "2025/09/B.pdf",
    }
