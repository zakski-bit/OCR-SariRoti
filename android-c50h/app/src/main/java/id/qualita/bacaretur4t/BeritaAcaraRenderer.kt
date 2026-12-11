package id.qualita.bacaretur4t

import org.json.JSONArray
import org.json.JSONObject
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

object BeritaAcaraRenderer {

    private fun esc(s: String): String = s
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("\"", "&quot;")

    fun renderHtml(doc: JSONObject): String {
        val ba = BeritaAcaraSchema.normalize(doc.optJSONObject("berita_acara"))
        val rows = doc.optJSONArray("rows") ?: JSONArray()
        val totalQty = doc.optInt("total_qty", 0)
        val quarCount = doc.optInt("quarantined_count", 0)
        val statusText = if (quarCount == 0 && rows.length() > 0) "TERVERIFIKASI PENUH" else "PARSIAL — $quarCount BARIS PERLU CEK"
        val statusColor = if (quarCount == 0 && rows.length() > 0) "#2d6a4f" else "#b45309"

        val rowsHtml = StringBuilder()
        for (i in 0 until rows.length()) {
            val r = rows.getJSONObject(i)
            val st = r.optString("status", "CONFIRMED")
            val qtyStr = if (r.isNull("qty")) "-" else r.optInt("qty", 0).toString()
            val badge = when {
                st == "OPERATOR_CONFIRMED" -> "OPERATOR ($qtyStr)"
                st.contains("QUARANTINE") -> "DITAHAN"
                else -> "TERBACA"
            }
            val badgeCls = when {
                st == "OPERATOR_CONFIRMED" -> "badge-operator"
                st.contains("QUARANTINE") -> "badge-quarantine"
                else -> "badge-confirmed"
            }
            rowsHtml.append(
                """
                <tr>
                    <td style="text-align:center;">${r.optInt("id", i + 1)}</td>
                    <td style="font-family:monospace;text-align:center;">${esc(r.optString("plu", "-"))}</td>
                    <td><strong>${esc(r.optString("name", "-"))}</strong></td>
                    <td style="text-align:center;">${esc(r.optString("model_name", "-"))}</td>
                    <td style="text-align:center;">${esc(r.optString("unit", "-"))}</td>
                    <td style="font-family:monospace;font-weight:bold;text-align:right;">$qtyStr</td>
                    <td style="text-align:center;font-family:monospace;">${esc(r.optString("conv", "-"))}</td>
                    <td style="text-align:center;font-family:monospace;">${esc(r.optString("batch", "-"))}</td>
                    <td style="text-align:center;font-family:monospace;">${esc(r.optString("exp_date", "-"))}</td>
                    <td style="text-align:center;"><span class="badge $badgeCls">$badge</span></td>
                    <td style="font-size:11px;color:#555;">${esc(r.optString("note", "-"))}</td>
                </tr>
                """.trimIndent()
            )
        }

        val tempat = ba.optString("tempat", "")
        val hari = ba.optString("hari", "")
        val tglTtd = ba.optString("tanggal_ttd", "")
        val dayDate = listOf(hari, tglTtd).filter { it.isNotBlank() }.joinToString(" ")
        val placeDate = when {
            tempat.isNotBlank() && dayDate.isNotBlank() -> "$tempat, $dayDate"
            else -> tempat.ifBlank { dayDate }
        }

        val sigs = ba.optJSONObject("signatures") ?: JSONObject()
        val sigHtml = StringBuilder()
        val slots = listOf(
            Triple("dibuat", "Dibuat Oleh,", "Operator Retur Gudang"),
            Triple("disetujui", "Disetujui Oleh,", "Kepala Distribusi & Logistik"),
            Triple("diterima", "Diterima Oleh,", "Penerima / QC Gudang")
        )
        for ((key, defLbl, defRole) in slots) {
            val s = sigs.optJSONObject(key) ?: JSONObject()
            var lbl = s.optString("label", defLbl).ifBlank { defLbl }
            if (!lbl.endsWith(",")) lbl += ","
            val role = s.optString("role", defRole)
            val name = s.optString("name", "")
            val imgData = s.optString("image_data", "")
            val sigVisual = if (imgData.startsWith("data:image/")) {
                """<img src="$imgData" alt="TTD ${esc(lbl)}" class="sig-img" />"""
            } else {
                """<div class="sig-spacer"></div>"""
            }
            val displayName = name.ifBlank { role }
            val roleSub = if (name.isNotBlank() && role.isNotBlank()) {
                """<div style="font-size:10px;color:#666;font-weight:normal;margin-top:2px;">${esc(role)}</div>"""
            } else ""
            sigHtml.append(
                """
                <div>
                    <p style="margin:0;font-size:10px;color:#666;">${esc(lbl)}</p>
                    <div class="sig-area">$sigVisual</div>
                    <div class="sig-box">( ${esc(displayName)} )$roleSub</div>
                </div>
                """.trimIndent()
            )
        }

        val nowStr = SimpleDateFormat("dd/MM/yyyy HH:mm", Locale.getDefault()).format(Date())
        val docId = doc.optString("id", "SCAN").uppercase(Locale.ROOT)
        val jamCetak = ba.optString("jam_cetak", "").ifBlank { "-" }

        return """
        <!DOCTYPE html>
        <html lang="id">
        <head>
        <meta charset="UTF-8">
        <title>Berita Acara Form 4T - ${esc(doc.optString("name", "Form 4T"))}</title>
        <style>
            @page { size: A4 portrait; margin: 14mm; }
            body { font-family: sans-serif; color: #222; margin: 0; padding: 16px; font-size: 12px; }
            .header { border-bottom: 2px solid #233f4a; padding-bottom: 10px; margin-bottom: 14px; display: flex; justify-content: space-between; align-items: flex-end; }
            .title h1 { font-size: 17px; margin: 0 0 3px; color: #233f4a; text-transform: uppercase; }
            .title p { margin: 0; color: #666; font-size: 11px; }
            .meta-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px 12px; background: #f8f9fa; border: 1px solid #ddd; padding: 10px 12px; border-radius: 4px; margin-bottom: 14px; }
            .meta-item span { display: block; font-size: 10px; color: #666; font-weight: bold; text-transform: uppercase; }
            .meta-item strong { font-size: 12px; color: #222; }
            table { width: 100%; border-collapse: collapse; margin-bottom: 18px; font-size: 11px; }
            th { background: #233f4a; color: white; padding: 6px; border: 1px solid #233f4a; text-align: left; font-size: 10px; }
            td { padding: 5px 6px; border: 1px solid #ddd; }
            .badge { display: inline-block; padding: 2px 5px; border-radius: 3px; font-size: 9px; font-weight: bold; font-family: monospace; }
            .badge-operator { background: #eaf4ee; color: #2d6a4f; border: 1px solid #95cbb4; }
            .badge-confirmed { background: #f0f0f0; color: #333; border: 1px solid #ccc; }
            .badge-quarantine { background: #f3e5df; color: #a74e38; border: 1px solid #d8a99a; }
            .place-date { text-align: right; font-size: 11px; color: #333; margin: 12px 0 8px; font-weight: 600; }
            .signatures { display: grid; grid-template-columns: repeat(3, 1fr); gap: 18px; margin-top: 10px; text-align: center; }
            .sig-area { height: 64px; display: flex; align-items: center; justify-content: center; margin: 6px 0 4px; }
            .sig-img { max-height: 60px; max-width: 165px; object-fit: contain; }
            .sig-spacer { height: 60px; }
            .sig-box { border-top: 1px solid #aaa; padding-top: 6px; font-weight: bold; font-size: 11px; }
            @media print { .no-print { display: none !important; } body { padding: 0; } }
        </style>
        </head>
        <body>
        <div class="no-print" style="margin-bottom:12px;padding:10px;background:#eaf4ee;border:1px solid #95cbb4;border-radius:6px;display:flex;justify-content:space-between;align-items:center;">
            <span><strong>Berita Acara Form 4T</strong> (Mode Offline Android)</span>
            <button onclick="window.AndroidPrint && window.AndroidPrint.printCurrentPage ? window.AndroidPrint.printCurrentPage() : window.print()" style="background:#233f4a;color:#fff;border:none;padding:8px 14px;border-radius:4px;font-weight:bold;">Cetak / Simpan PDF</button>
        </div>
        <div class="header">
            <div class="title">
                <h1>BERITA ACARA REKONSILIASI RETUR (FORM 4T)</h1>
                <p>Qualita Indonesia &bull; Sistem Audit Dot-Matrix Offline</p>
            </div>
            <div style="text-align:right;font-size:10px;color:#666;">
                <div>ID: <strong>$docId</strong></div>
                <div>Dicetak: $nowStr</div>
            </div>
        </div>
        <div class="meta-grid">
            <div class="meta-item"><span>Nomor TPP</span><strong>${esc(ba.optString("nomor_tpp", "-").ifBlank { "-" })}</strong></div>
            <div class="meta-item"><span>Nama WH</span><strong>${esc(ba.optString("nama_wh", "-").ifBlank { "-" })}</strong></div>
            <div class="meta-item"><span>Tgl Retur</span><strong>${esc(ba.optString("tgl_retur", "-").ifBlank { "-" })}</strong></div>
            <div class="meta-item"><span>Telepon</span><strong>${esc(ba.optString("telepon", "-").ifBlank { "-" })}</strong></div>
            <div class="meta-item"><span>Jam Cetak</span><strong>${esc(jamCetak)}</strong></div>
            <div class="meta-item"><span>Total Kuantitas</span><strong>$totalQty pcs (${rows.length()} baris)</strong></div>
            <div class="meta-item" style="grid-column:span 3;"><span>Status</span><strong style="color:$statusColor;">$statusText</strong></div>
        </div>
        <table>
            <thead>
                <tr><th>No</th><th>PLU</th><th>Nama Barang</th><th>Model</th><th>Sat</th><th>Qty</th><th>Konv</th><th>Batch</th><th>Exp</th><th>Status</th><th>Catatan</th></tr>
            </thead>
            <tbody>$rowsHtml</tbody>
            <tfoot>
                <tr style="background:#f0f4f3;font-weight:bold;">
                    <td colspan="5" style="text-align:right;">TOTAL KUANTITAS:</td>
                    <td style="text-align:right;font-family:monospace;">$totalQty pcs</td>
                    <td colspan="5"></td>
                </tr>
            </tfoot>
        </table>
        ${if (placeDate.isNotBlank()) """<div class="place-date">${esc(placeDate)}</div>""" else ""}
        <div class="signatures">$sigHtml</div>
        </body>
        </html>
        """.trimIndent()
    }
}
