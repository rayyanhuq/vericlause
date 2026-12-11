"""Generate a deterministic multi-page sample contract PDF plus labelled retrieval cases.

Usage:  python -m scripts.make_sample_contract [--out samples]
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import pymupdf

PAGE_W, PAGE_H = 595.0, 842.0
MARGIN_L, MARGIN_R = 72.0, 72.0
TOP, BOTTOM = 80.0, 770.0
TEXT_W = PAGE_W - MARGIN_L - MARGIN_R


@dataclass(frozen=True)
class Para:
    text: str
    style: str = "body"  # title | article | body


CONTRACT: list[Para] = [
    Para("MASTER SERVICES AGREEMENT", "title"),
    Para(
        "This Master Services Agreement (the \"Agreement\") is entered into as of January 1, 2026 "
        "by and between Northwind Analytics, Inc., a Delaware corporation (the \"Supplier\"), and "
        "Contoso Retail Holdings LLC, a Delaware limited liability company (the \"Customer\"). The "
        "Supplier provides data analytics and software implementation services, and the Customer "
        "wishes to engage the Supplier on the terms set out below."
    ),
    Para(
        "WHEREAS, the Customer operates a network of retail stores and e-commerce channels and "
        "requires advanced analytics capabilities to improve inventory planning, demand forecasting "
        "and customer segmentation; and WHEREAS, the Supplier has the expertise, personnel and "
        "tooling necessary to deliver such capabilities in accordance with the standards of care "
        "customary in its industry; NOW, THEREFORE, in consideration of the mutual covenants "
        "contained herein and for other good and valuable consideration, the receipt and "
        "sufficiency of which are hereby acknowledged, the parties agree as follows."
    ),
    Para(
        "Capitalised terms used but not defined in the body of this Agreement have the meanings "
        "given to them in Article 1, and references to Articles and Sections are to the articles "
        "and sections of this Agreement unless expressly stated otherwise."
    ),
    Para("ARTICLE 1. DEFINITIONS", "article"),
    Para(
        "1.1 \"Affiliate\" means any entity that directly or indirectly controls, is controlled by, "
        "or is under common control with a party, where control means ownership of more than fifty "
        "percent (50%) of the voting interests of such entity."
    ),
    Para(
        "1.2 Confidential Information. \"Confidential Information\" means all non-public business, "
        "technical or financial information disclosed by one party to the other in connection with "
        "this Agreement that is marked as confidential or that a reasonable person would understand "
        "to be confidential given the nature of the information and the circumstances of disclosure."
    ),
    Para(
        "1.3 Services. \"Services\" means the analytics, consulting and implementation services "
        "described in each statement of work executed by the parties and expressly referencing "
        "this Agreement, together with any deliverables identified therein."
    ),
    Para("ARTICLE 2. TERM AND TERMINATION", "article"),
    Para(
        "2.1 Term. This Agreement commences on the Effective Date and continues for an initial term "
        "of three (3) years, after which it renews automatically for successive one (1) year periods "
        "unless either party gives written notice of non-renewal at least ninety (90) days before the "
        "end of the then-current term."
    ),
    Para(
        "2.2 Termination for Convenience. Either party may terminate this Agreement upon thirty (30) "
        "days prior written notice to the other party for any reason or no reason. Upon such "
        "termination the Customer shall pay the Supplier for all Services performed and expenses "
        "reasonably incurred up to the effective date of termination, and neither party shall be "
        "liable to the other for any compensation, damages or losses arising solely from the exercise "
        "of this right of termination, provided that the notice is delivered in accordance with "
        "Section 6.3 of this Agreement."
    ),
    Para(
        "2.3 Termination for Cause. Either party may terminate this Agreement immediately by written "
        "notice if the other party (a) commits a material breach that remains uncured thirty (30) days "
        "after receiving written notice describing the breach in reasonable detail; (b) becomes "
        "insolvent or makes an assignment for the benefit of creditors; or (c) is the subject of any "
        "proceeding under bankruptcy or insolvency law that is not dismissed within sixty (60) days."
    ),
    Para("ARTICLE 3. FEES AND PAYMENT", "article"),
    Para(
        "3.1 Fees. The Customer shall pay the fees set out in the applicable statement of work. "
        "Unless otherwise stated, the Supplier shall invoice monthly in arrears and each invoice is "
        "payable within forty-five (45) days of the invoice date."
    ),
    Para(
        "3.2 Late Payment. Any undisputed amount not paid when due shall bear interest at the rate of "
        "one and one-half percent (1.5%) per month, or the maximum rate permitted by applicable law, "
        "whichever is lower, from the due date until the date of payment in full."
    ),
    Para(
        "3.3 Taxes. All fees are exclusive of sales, use, value-added and similar taxes, which the "
        "Customer shall bear, other than taxes based on the Supplier's net income."
    ),
    Para("ARTICLE 4. CONFIDENTIALITY", "article"),
    Para(
        "4.1 Obligations. The receiving party shall use the disclosing party's Confidential "
        "Information solely to perform or exercise its rights under this Agreement and shall protect "
        "it using at least the same degree of care it uses for its own confidential information, and "
        "in no event less than reasonable care. Confidential Information may be disclosed only to "
        "employees, contractors and advisors who need to know it and who are bound by written "
        "obligations of confidentiality no less protective than those in this Article."
    ),
    Para(
        "4.2 Exclusions. Confidential Information does not include information that (a) is or becomes "
        "publicly available through no breach of this Agreement; (b) was lawfully known to the "
        "receiving party before disclosure; (c) is independently developed without use of the "
        "disclosing party's information; or (d) is rightfully received from a third party without "
        "restriction on disclosure."
    ),
    Para("ARTICLE 5. LIMITATION OF LIABILITY", "article"),
    Para(
        "5.1 Liability Cap. Except for the excluded matters in Section 5.3, each party's total "
        "aggregate liability arising out of or related to this Agreement, whether in contract, tort "
        "or otherwise, shall not exceed the total fees paid or payable by the Customer to the "
        "Supplier under this Agreement during the twelve (12) months immediately preceding the "
        "event giving rise to the claim."
    ),
    Para(
        "5.2 Exclusion of Consequential Damages. In no event shall either party be liable to the "
        "other for any indirect, incidental, special, exemplary or consequential damages, including "
        "loss of profits, revenue, data or goodwill, even if advised of the possibility of such "
        "damages."
    ),
    Para(
        "5.3 Excluded Matters. The limitations in this Article do not apply to a party's "
        "indemnification obligations, breach of Article 4, gross negligence, or wilful misconduct."
    ),
    Para("ARTICLE 6. GENERAL", "article"),
    Para(
        "6.1 Governing Law. This Agreement and any dispute arising out of or relating to it shall be "
        "governed by the laws of the State of Delaware, without regard to its conflict of laws "
        "principles."
    ),
    Para(
        "6.2 Dispute Resolution. Any dispute that the parties cannot resolve through good-faith "
        "negotiation within thirty (30) days shall be finally settled by binding arbitration "
        "administered by the American Arbitration Association in Wilmington, Delaware, before a "
        "single arbitrator."
    ),
    Para(
        "6.3 Notices. All notices under this Agreement must be in writing and delivered by hand, by "
        "internationally recognised courier, or by email with confirmation of receipt, to the "
        "address most recently designated by the receiving party."
    ),
]

RETRIEVAL_CASES: list[dict[str, str]] = [
    {"query": "Can either party terminate for convenience and how much notice is required?", "expect_clause": "2.2"},
    {"query": "What interest is charged on late payments?", "expect_clause": "3.2"},
    {"query": "Which state's law governs the agreement?", "expect_clause": "6.1"},
    {"query": "What is the cap on liability?", "expect_clause": "5.1"},
    {"query": "clause 4.2 exclusions from confidential information", "expect_clause": "4.2"},
    {"query": "How long is the cure period after a material breach?", "expect_clause": "2.3"},
    {"query": "Is either party liable for lost profits or consequential damages?", "expect_clause": "5.2"},
    {"query": "How are disputes resolved, arbitration?", "expect_clause": "6.2"},
]

_STYLES: dict[str, tuple[str, float, float, float]] = {
    # style -> (fontname, size, leading, space_after)
    "title": ("hebo", 15.0, 20.0, 14.0),
    "article": ("hebo", 11.0, 15.0, 7.0),
    "body": ("helv", 10.5, 14.5, 8.0),
}


def _wrap(text: str, fontname: str, size: float, width: float) -> list[str]:
    lines: list[str] = []
    current = ""
    for word in text.split():
        trial = f"{current} {word}".strip()
        if pymupdf.get_text_length(trial, fontname=fontname, fontsize=size) <= width:
            current = trial
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def build_sample_contract(path: Path) -> Path:
    doc = pymupdf.open()
    page = doc.new_page(width=PAGE_W, height=PAGE_H)
    y = TOP
    for para in CONTRACT:
        fontname, size, leading, after = _STYLES[para.style]
        lines = _wrap(para.text, fontname, size, TEXT_W)
        for line in lines:
            if y + leading > BOTTOM:
                page = doc.new_page(width=PAGE_W, height=PAGE_H)
                y = TOP
            width = pymupdf.get_text_length(line, fontname=fontname, fontsize=size)
            x = (PAGE_W - width) / 2 if para.style == "title" else MARGIN_L
            page.insert_text((x, y), line, fontname=fontname, fontsize=size)
            y += leading
        y += after
    total = doc.page_count
    for index, pg in enumerate(doc, start=1):
        pg.insert_text((MARGIN_L, 40.0), "MASTER SERVICES AGREEMENT - CONFIDENTIAL", fontname="helv", fontsize=8)
        pg.insert_text((PAGE_W / 2 - 25, 815.0), f"Page {index} of {total}", fontname="helv", fontsize=8)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(path)
    doc.close()
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("samples"))
    args = parser.parse_args()
    pdf = build_sample_contract(args.out / "sample_msa.pdf")
    cases = args.out / "retrieval_cases.json"
    cases.write_text(json.dumps(RETRIEVAL_CASES, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {pdf} and {cases}")


if __name__ == "__main__":
    main()
