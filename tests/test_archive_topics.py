import json

import pytest

from scripts import archive_topics

DOCUMENTS = [
    [2, "Newer", "N/2", "02/01/2020", None, "https://x/Circulars/Y2019-2020/b.pdf", "2019-2020", 1],
    [1, "Older", "N/1", "01/01/2020", "https://x/Circulars/Y2019-2020/a.pdf", None, "2019-2020", 2],
]


def milestone_specs(date="2020-01-01"):
    return {
        "eras": [{"id": "e", "key": "2020", "title": "Period"}],
        "milestones": [
            {
                "id": "m",
                "era": "e",
                "title": "T",
                "category": "C",
                "summary": "S",
                "circulars": [{"date": date, "file": "Y2019-2020/a.pdf", "text": "phrase"}],
            }
        ],
    }


def test_milestone_opens_the_named_circular():
    (milestone,) = archive_topics.generate_milestones_data(DOCUMENTS, milestone_specs())["milestones"]
    assert milestone["circular_ids"] == [1]
    assert milestone["date"] == "01/01/2020"


def test_milestone_with_a_missing_circular_stops_the_build():
    with pytest.raises(ValueError, match="not in the catalogue"):
        archive_topics.generate_milestones_data(DOCUMENTS, milestone_specs(date="2020-01-05"))


def test_recorded_milestones_are_complete():
    specs = json.loads(archive_topics.MILESTONES_PATH.read_text(encoding="utf-8"))
    eras = {era["id"] for era in specs["eras"]}
    for milestone in specs["milestones"]:
        assert milestone["era"] in eras
        assert milestone["circulars"] and all(circular["text"] for circular in milestone["circulars"])


@pytest.mark.parametrize(
    "title",
    [
        "Supply of information under RTI Act, 2005 - Shri A Person HO",
        "RTI application of A Person HO",
        "Supply of information under RTI Act, 2005 to A Person HO",
        "Supply of information under RTI Act, 2005 on training - A Person",
        "सूचना का अधिकार अधिनियम, 2005 के अंतर्गत सूचना उपलब्ध कराना - श्री क ख",
    ],
)
def test_rti_requests_are_internal_and_hidden(title):
    assert archive_topics.hides_applicant("rti_act", title)
    assert archive_topics.determine_tier("citizen_services_rti", "rti_act", title) == "admin"
    # The wording decides even when the classifier chose another topic.
    assert archive_topics.hides_applicant("general", title)


@pytest.mark.parametrize(
    "title",
    [
        "Submission of Annual return for the year 2011-2012 under RTI Act, 2005 HO",
        "Office Order regarding designated CAPIO, CPIO and First Appellate Authority under RTI Act, 2005 HO",
        'National Workshop on "Right to Information Act" - Inviting Nominations',
    ],
)
def test_rti_administration_keeps_its_title(title):
    assert not archive_topics.hides_applicant("rti_act", title)


def test_other_circulars_are_not_treated_as_rti():
    assert not archive_topics.hides_applicant("claims", "Settlement of claims - part I")
    judgment = "Important Supreme Court judgment relating to RTI Act, 2005 HO"
    assert archive_topics.determine_tier("legal_litigation", "court_cases", judgment) == "policy"
