"""
Formal Reconciliation Report Exporter (Excel .xlsx & Berita Acara PDF Layout).
Generates audit-ready spreadsheets with OpenPyXL, styled headers, color-coded rows,
and executive signature blocks.
"""

import base64
import datetime
import io
import os
from typing import Dict, Any, Optional
import openpyxl
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPORTS_DIR = os.path.join(BASE_DIR, "assets", "reports")


def generate_excel_report(doc_data: Dict[str, Any], output_path: Optional[str] = None) -> str:
    """
    Generates a beautifully styled, executive Form 4T Reconciliation Excel Workbook.
    """
    os.makedirs(REPORTS_DIR, exist_ok=True)
    doc_id = doc_data.get("id") or doc_data.get("doc_id", "dokumen")

    if not output_path:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"Berita_Acara_Retur_{doc_id}_{timestamp}.xlsx"
        output_path = os.path.join(REPORTS_DIR, filename)

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Berita Acara Form 4T"

    # Ensure grid lines are visible
    ws.views.sheetView[0].showGridLines = True

    # Palette
    COLOR_PRIMARY = "233F4A"    # Dark Slate Carbon
    COLOR_CONFIRM = "EAF4EE"    # Light Mint Emerald
    COLOR_CONFIRM_TXT = "2D6A4F" # Dark Emerald
    COLOR_REVIEW = "F3E5DF"     # Light Amber
    COLOR_REVIEW_TXT = "A74E38"  # Dark Brown
    COLOR_ALT_ROW = "F9F9F6"    # Subtle Off-White Paper

    # Fonts
    font_title = Font(name="Segoe UI", size=15, bold=True, color="233F4A")
    font_subtitle = Font(name="Segoe UI", size=10, italic=True, color="626B66")
    font_meta_label = Font(name="Segoe UI", size=9, bold=True, color="626B66")
    font_meta_val = Font(name="Segoe UI", size=9, bold=True, color="222927")
    font_tbl_header = Font(name="Segoe UI", size=10, bold=True, color="FFFFFF")
    font_tbl_data = Font(name="Segoe UI", size=9, color="222927")
    font_tbl_num = Font(name="Consolas", size=9, bold=True, color="222927")
    font_signature = Font(name="Segoe UI", size=9, bold=True, color="222927")

    # Fills
    fill_tbl_header = PatternFill(start_color=COLOR_PRIMARY, end_color=COLOR_PRIMARY, fill_type="solid")
    fill_confirm = PatternFill(start_color=COLOR_CONFIRM, end_color=COLOR_CONFIRM, fill_type="solid")
    fill_review = PatternFill(start_color=COLOR_REVIEW, end_color=COLOR_REVIEW, fill_type="solid")
    fill_alt = PatternFill(start_color=COLOR_ALT_ROW, end_color=COLOR_ALT_ROW, fill_type="solid")
    fill_white = PatternFill(start_color="FFFFFF", end_color="FFFFFF", fill_type="solid")

    # Borders
    thin_border_side = Side(border_style="thin", color="D1D0C7")
    tbl_border = Border(left=thin_border_side, right=thin_border_side, top=thin_border_side, bottom=thin_border_side)
    thick_bottom_side = Side(border_style="medium", color="233F4A")
    double_bottom_side = Side(border_style="double", color="233F4A")
    total_border = Border(top=thin_border_side, bottom=double_bottom_side)

    # 1. Title Banner
    ws["B2"] = "BERITA ACARA REKONSILIASI PENERIMAAN RETUR (FORM 4T)"
    ws["B2"].font = font_title
    ws["B3"] = "Sistem Verifikasi Otomatis Dot-Matrix OCR & Triage Operator"
    ws["B3"].font = font_subtitle

    # 2. Metadata Block (with strict audit gate + Form 4T Berita Acara fields)
    from ocr_engine import compute_audit_verification_summary
    from form4t_metadata import normalize_berita_acara

    ba = normalize_berita_acara(doc_data.get("berita_acara"))
    jam_cetak_val = ba.get("jam_cetak") or (doc_data.get("signature") if doc_data.get("signature") not in ("dynamic", "unrecognized") else "") or "-"
    audit_summary = compute_audit_verification_summary(doc_data)
    now_str = datetime.datetime.now().strftime("%d %B %Y, %H:%M:%S")
    qty_label = f"{doc_data.get('total_qty', 0):,} pcs"
    if not audit_summary["is_fully_verified"]:
        qty_label += f" (Parsial: {audit_summary['confirmed_rows']}/{audit_summary['total_rows']} baris)"

    day_date_txt = " ".join(p for p in (ba.get("hari"), ba.get("tanggal_ttd")) if p).strip()
    if ba.get("tempat") and day_date_txt:
        place_date_txt = f"{ba.get('tempat')}, {day_date_txt}"
    else:
        place_date_txt = ba.get("tempat") or day_date_txt or "-"

    meta_left = [
        ("ID Dokumen", str(doc_id).upper()),
        ("Nama Lembar", doc_data.get("name", "Form 4T Retur")),
        ("Waktu Rekonsiliasi", now_str),
        ("Status Audit", audit_summary["status_label"]),
        ("Total Kuantitas", qty_label),
    ]
    meta_right = [
        ("Nomor TPP", ba.get("nomor_tpp") or "-"),
        ("Nama WH", ba.get("nama_wh") or "-"),
        ("Tgl Retur", ba.get("tgl_retur") or "-"),
        ("Telepon", ba.get("telepon") or "-"),
        ("Jam Cetak", jam_cetak_val),
    ]

    for offset in range(len(meta_left)):
        r_idx = 5 + offset
        ws.cell(row=r_idx, column=2, value=meta_left[offset][0]).font = font_meta_label
        ws.cell(row=r_idx, column=3, value=meta_left[offset][1]).font = font_meta_val
        ws.cell(row=r_idx, column=6, value=meta_right[offset][0]).font = font_meta_label
        ws.cell(row=r_idx, column=7, value=meta_right[offset][1]).font = font_meta_val

    ws.cell(row=10, column=2, value="Tempat, Hari / Tgl").font = font_meta_label
    ws.cell(row=10, column=3, value=place_date_txt).font = font_meta_val

    # 3. Table Header
    headers = [
        ("NO", 6, Alignment(horizontal="center")),
        ("PLU", 11, Alignment(horizontal="center")),
        ("NAMA BARANG / ROTI", 34, Alignment(horizontal="left")),
        ("MODEL", 14, Alignment(horizontal="center")),
        ("SAT", 8, Alignment(horizontal="center")),
        ("QTY FISIK", 12, Alignment(horizontal="right")),
        ("KONVERSI", 11, Alignment(horizontal="center")),
        ("NO BATCH", 16, Alignment(horizontal="center")),
        ("EXP DATE", 13, Alignment(horizontal="center")),
        ("STATUS VERIFIKASI", 20, Alignment(horizontal="center")),
        ("KETERANGAN / CATATAN", 28, Alignment(horizontal="left"))
    ]

    tbl_start_row = 12
    for col_idx, (h_text, width, align) in enumerate(headers, start=2):
        cell = ws.cell(row=tbl_start_row, column=col_idx, value=h_text)
        cell.font = font_tbl_header
        cell.fill = fill_tbl_header
        cell.alignment = align
        cell.border = tbl_border
        col_letter = get_column_letter(col_idx)
        ws.column_dimensions[col_letter].width = width

    # 4. Table Rows
    curr_row = tbl_start_row + 1
    rows = doc_data.get("rows", [])

    for r in rows:
        row_no = r.get("id") or r.get("row_id") or (curr_row - tbl_start_row)
        status = r.get("status", "CONFIRMED")
        raw_qty = r.get("qty")
        qty_val = 0 if raw_qty is None else int(raw_qty)
        qty_cell_val = "-" if raw_qty is None else qty_val

        # Row styling based on status
        if status == "OPERATOR_CONFIRMED":
            row_fill = fill_confirm
            status_txt = f"OPERATOR ({qty_val})"
            status_font = Font(name="Segoe UI", size=9, bold=True, color=COLOR_CONFIRM_TXT)
        elif status in ["QUARANTINE", "QUARANTINE_REVIEW"]:
            row_fill = fill_review
            status_txt = "DITAHAN REVIEW"
            status_font = Font(name="Segoe UI", size=9, bold=True, color=COLOR_REVIEW_TXT)
        else:
            row_fill = fill_alt if (curr_row % 2 == 0) else fill_white
            status_txt = "TERBACA TEGAS"
            status_font = font_tbl_data

        cells_data = [
            (row_no, font_tbl_num, Alignment(horizontal="center")),
            (r.get("plu", "-") or "-", font_tbl_num, Alignment(horizontal="center")),
            (r.get("name", "-") or "-", font_tbl_data, Alignment(horizontal="left")),
            (r.get("model_name") or "-", font_tbl_data, Alignment(horizontal="center")),
            (r.get("unit", "-") or "-", font_tbl_data, Alignment(horizontal="center")),
            (qty_cell_val, font_tbl_num, Alignment(horizontal="right")),
            (r.get("conv") or "-", font_tbl_data, Alignment(horizontal="center")),
            (r.get("batch") or "-", font_tbl_data, Alignment(horizontal="center")),
            (r.get("exp_date") or "-", font_tbl_data, Alignment(horizontal="center")),
            (status_txt, status_font, Alignment(horizontal="center")),
            ((r.get("keterangan") if r.get("keterangan") and r.get("keterangan") != "-" else r.get("note")) or "-", font_tbl_data, Alignment(horizontal="left"))
        ]

        for col_idx, (val, c_font, c_align) in enumerate(cells_data, start=2):
            cell = ws.cell(row=curr_row, column=col_idx, value=val)
            cell.font = c_font
            cell.fill = row_fill
            cell.alignment = c_align
            cell.border = tbl_border

        curr_row += 1

    # 5. Summary / Total Row
    total_qty_sum = sum(int(r.get("qty")) for r in rows if r.get("qty") is not None)
    ws.cell(row=curr_row, column=2, value="TOTAL").font = Font(name="Segoe UI", size=10, bold=True, color="233F4A")
    ws.cell(row=curr_row, column=2).alignment = Alignment(horizontal="center")
    ws.cell(row=curr_row, column=2).border = total_border

    for c in range(3, 7):
        ws.cell(row=curr_row, column=c).border = total_border

    qty_total_cell = ws.cell(row=curr_row, column=7, value=f"{total_qty_sum:,} pcs")
    qty_total_cell.font = Font(name="Consolas", size=11, bold=True, color="233F4A")
    qty_total_cell.alignment = Alignment(horizontal="right")
    qty_total_cell.border = total_border

    for c in range(8, 13):
        ws.cell(row=curr_row, column=c).border = total_border

    # 6. Signature Block (synchronized with Menu 3 Berita Acara)
    sig_start = curr_row + 2
    if place_date_txt != "-":
        date_cell = ws.cell(row=sig_start, column=11, value=place_date_txt)
        date_cell.font = font_meta_val
        date_cell.alignment = Alignment(horizontal="right")
        sig_row = sig_start + 1
    else:
        sig_row = sig_start + 1

    sigs = ba.get("signatures") or {}
    sig_slots = [
        ("dibuat", "Dibuat Oleh,", "Operator Retur", 3),
        ("disetujui", "Disetujui Oleh,", "Kepala Logistik", 6),
        ("diterima", "Diterima Oleh,", "Penerima / QC", 9),
    ]
    for r_h in range(sig_row + 1, sig_row + 4):
        ws.row_dimensions[r_h].height = 20

    for slot_key, default_lbl, default_role, anchor_col in sig_slots:
        slot = sigs.get(slot_key) or {}
        lbl_txt = str(slot.get("label") or default_lbl).strip()
        if lbl_txt and not lbl_txt.endswith(","):
            lbl_txt += ","
        role_txt = str(slot.get("role") or default_role).strip()
        name_txt = str(slot.get("name") or "").strip()

        lbl_cell = ws.cell(row=sig_row, column=anchor_col, value=lbl_txt)
        lbl_cell.font = font_meta_label
        lbl_cell.alignment = Alignment(horizontal="center")

        img_data = str(slot.get("image_data") or "").strip()
        if img_data.startswith("data:image/") and "," in img_data:
            try:
                b64_part = img_data.split(",", 1)[1]
                raw_bytes = base64.b64decode(b64_part)
                xl_img = XLImage(io.BytesIO(raw_bytes))
                xl_img.width = 135
                xl_img.height = 48
                anchor_cell = f"{get_column_letter(anchor_col)}{sig_row + 1}"
                ws.add_image(xl_img, anchor_cell)
            except Exception:
                pass

        disp = name_txt if name_txt else role_txt
        name_cell = ws.cell(row=sig_row + 4, column=anchor_col, value=f"( {disp} )")
        name_cell.font = font_signature
        name_cell.alignment = Alignment(horizontal="center")
        if name_txt and role_txt:
            sub_cell = ws.cell(row=sig_row + 5, column=anchor_col, value=role_txt)
            sub_cell.font = font_subtitle
            sub_cell.alignment = Alignment(horizontal="center")

    wb.save(output_path)
    return output_path
