"""Answer_sheet.xlsx: a clearer replacement for the cardiologist review
pack's answer_form.csv (per-request feedback that "diagnosis present /
absent" was unclear with three diagnoses in one pool). Same 70 ECGs,
same order (review_001.png .. review_070.png), same numbering - this
script only reformats the answer sheet, it does not touch
results/38_cardiologist_review/images/ or re-run the selection/shuffle
in scripts/38_cardiologist_review_pack.py.

Columns: ECG no., First-degree AV block, Complete RBBB, Complete LBBB
(each a Yes/No/Unsure dropdown), PR in ms, Image quality (Good/Poor),
Comment. No diagnosis, record ID, or model result is written anywhere
in the sheet or its metadata - the cardiologist reads all three
diagnosis columns for every image, exactly as for the CSV original.
"""
import json
from pathlib import Path

from openpyxl import Workbook
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.utils import get_column_letter

IN_DIR = Path("results/38_cardiologist_review")
OUT_PATH = IN_DIR / "Answer_sheet.xlsx"

HEADERS = ["ECG no.", "First-degree AV block", "Complete RBBB", "Complete LBBB",
           "PR in ms", "Image quality", "Comment"]


def main():
    key = json.loads((IN_DIR / "ANSWER_KEY_do_not_share.json").read_text())
    n = len(key)
    review_ids = [row["review_id"] for row in key]  # order as already shuffled in script 38
    assert review_ids == sorted(review_ids), "review_ids must already be in review_001..review_NNN order"
    images_present = sorted(p.name for p in (IN_DIR / "images").glob("review_*.png"))
    assert images_present == [f"{rid}.png" for rid in review_ids], \
        "answer sheet row order must match the image files exactly"

    wb = Workbook()
    wb.properties.creator = ""
    wb.properties.lastModifiedBy = ""
    wb.properties.title = "Cardiologist review - answer sheet"
    wb.properties.subject = ""
    wb.properties.description = ""
    wb.properties.keywords = ""
    wb.properties.category = ""
    wb.properties.company = ""

    ws = wb.active
    ws.title = "Answers"
    ws.append(HEADERS)
    for col in range(1, len(HEADERS) + 1):
        ws.column_dimensions[get_column_letter(col)].width = 20 if col > 1 else 10
    ws.column_dimensions["G"].width = 40

    for i, rid in enumerate(review_ids, start=1):
        ecg_no = int(rid.split("_")[1])
        ws.append([ecg_no, None, None, None, None, None, None])

    last_row = n + 1
    yes_no_unsure = DataValidation(type="list", formula1='"Yes,No,Unsure"', allow_blank=True, showDropDown=False)
    good_poor = DataValidation(type="list", formula1='"Good,Poor"', allow_blank=True, showDropDown=False)
    ws.add_data_validation(yes_no_unsure)
    ws.add_data_validation(good_poor)
    for col_letter in ["B", "C", "D"]:
        yes_no_unsure.add(f"{col_letter}2:{col_letter}{last_row}")
    good_poor.add(f"F2:F{last_row}")

    wb.save(OUT_PATH)
    print(f"Wrote {OUT_PATH} ({n} rows, ECG no. {review_ids[0]}..{review_ids[-1]})")


if __name__ == "__main__":
    main()
