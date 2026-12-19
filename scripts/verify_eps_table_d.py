"""Check the 2024 Table D against both language columns in the original PDF."""

import argparse
import hashlib
import json
import re
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
PAIR = re.compile(r'(?m)^(\d{1,3})[ \t]*\n[ \t]*(\d+\.\d{2})(?:[”".\]]*)[ \t]*$')


def read_rows(source, numbers):
    rows = []
    for page in source["pages"]:
        if page["page_number"] not in numbers:
            continue
        rows.extend(
            dict(months=int(m), factor=f, page_number=page["page_number"]) for m, f in PAIR.findall(page["text"])
        )
    if [r["months"] for r in rows] != list(range(1, 114)):
        raise ValueError("Expected 113 ordered source rows")
    return rows


def verify(source, pdf_path, hindi_pages=range(3, 7), english_pages=range(7, 10)):
    import pymupdf

    if hashlib.sha256(pdf_path.read_bytes()).hexdigest() != source["pdf_sha256"]:
        raise ValueError("PDF digest differs from extracted source")
    hindi, english = read_rows(source, hindi_pages), read_rows(source, english_pages)
    if [(r["months"], r["factor"]) for r in hindi] != [(r["months"], r["factor"]) for r in english]:
        raise ValueError("Hindi and English factors disagree")
    with pymupdf.open(pdf_path) as pdf:
        for row in hindi + english:
            words = pdf[row["page_number"] - 1].get_text("words")
            month = [w for w in words if w[4] == str(row["months"])]
            factors = [w for w in words if w[4].rstrip('”.]') == row["factor"]]
            aligned = [
                (m, f) for m in month for f in factors if m[0] < f[0] and abs((m[1] + m[3]) / 2 - (f[1] + f[3]) / 2) < 1
            ]
            if len(aligned) != 1:
                raise ValueError(f"Ambiguous visual row alignment for {row}")
    return dict(
        schema_version=1,
        document_id=source["document_id"],
        source_url=source["source_url"],
        pdf_sha256=source["pdf_sha256"],
        verification="Native Hindi and English factors agree; PDF row coordinates agree",
        limitations=[
            "This is the 2024 gazette table only. It is not a current entitlement calculator.",
            "The covering circular contains settlement-date and age-58 conditions.",
            "No service rounding, eligible wage determination or transition applicability is inferred.",
            "The 2026 Scheme uses Table-IV and requires separate review.",
            "Automated bilingual and coordinate checks do not constitute an independent legal review.",
        ],
        rows=[
            dict(months=e["months"], factor=e["factor"], english_page=e["page_number"], hindi_page=h["page_number"])
            for h, e in zip(hindi, english, strict=True)
        ],
    )


def verify_2026(pdf_path):
    import pymupdf

    source_path = BASE / "policy_data/eps_withdrawal/sources/eps-scheme-2026-06-29.json"
    recorded = json.loads(source_path.read_bytes())
    with pymupdf.open(pdf_path) as pdf:
        source = dict(
            recorded,
            pages=[dict(page_number=i + 1, text=pdf[i].get_text("text")) for i in [*range(32, 38), *range(74, 79)]],
        )
    result = verify(source, pdf_path, range(33, 39), range(75, 80))
    prior = json.loads((BASE / "policy_data/eps_withdrawal/table_d_2024.json").read_bytes())
    current = [(r["months"], r["factor"]) for r in result["rows"]]
    previous = [(r["months"], r["factor"]) for r in prior["rows"]]
    result["table"] = "2026 Table-IV"
    result["comparison_2024"] = dict(
        document_id=prior["document_id"], pdf_sha256=prior["pdf_sha256"], factors_identical=current == previous
    )
    result["limitations"] = [
        "This verifies the principal 2026 Gazette Table-IV extraction only.",
        "Equal factors do not establish identical eligibility or transition rules.",
        "No benefit amount, service rounding or case-specific applicability is calculated.",
        "Corrigenda and amendments require separate consideration.",
        "Automated bilingual and coordinate checks do not constitute an independent legal review.",
    ]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--edition", choices=["2024", "2026"], default="2024")
    args = parser.parse_args()
    source = json.loads((BASE / "policy_data/eps_withdrawal/sources/eps-wb-2024-06-24.json").read_bytes())
    result = verify_2026(args.pdf) if args.edition == "2026" else verify(source, args.pdf)
    output = args.output or BASE / (
        "policy_data/eps_withdrawal/" + ("table_iv_2026.json" if args.edition == "2026" else "table_d_2024.json")
    )
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", "utf8")
    print(f"Checked {len(result['rows'])} factors in both languages and original PDF rows")


if __name__ == "__main__":
    main()
