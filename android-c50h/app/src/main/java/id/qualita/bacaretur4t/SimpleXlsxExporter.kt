package id.qualita.bacaretur4t

import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

/**
 * Lightweight zero-dependency OOXML `.xlsx` generator for offline Android export.
 */
object SimpleXlsxExporter {

    private fun escXml(s: String): String = s
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("\"", "&quot;")
        .replace("'", "&apos;")

    private fun colLetter(col1Based: Int): String {
        var n = col1Based
        val sb = StringBuilder()
        while (n > 0) {
            val rem = (n - 1) % 26
            sb.append(('A'.code + rem).toChar())
            n = (n - 1) / 26
        }
        return sb.reverse().toString()
    }

    fun exportXlsx(doc: JSONObject, outFile: File) {
        val ba = BeritaAcaraSchema.normalize(doc.optJSONObject("berita_acara"))
        val rows = doc.optJSONArray("rows") ?: JSONArray()
        val sheetRows = ArrayList<List<Any?>>()

        sheetRows.add(listOf("BERITA ACARA REKONSILIASI PENERIMAAN RETUR (FORM 4T)"))
        sheetRows.add(listOf("Qualita Indonesia - Offline Android Audit"))
        sheetRows.add(emptyList())
        sheetRows.add(listOf("ID Dokumen", doc.optString("id", ""), "", "Nomor TPP", ba.optString("nomor_tpp", "-").ifBlank { "-" }))
        sheetRows.add(listOf("Nama WH", ba.optString("nama_wh", "-").ifBlank { "-" }, "", "Tgl Retur", ba.optString("tgl_retur", "-").ifBlank { "-" }))
        sheetRows.add(listOf("Telepon", ba.optString("telepon", "-").ifBlank { "-" }, "", "Jam Cetak", ba.optString("jam_cetak", "-").ifBlank { "-" }))

        val placeDate = listOf(ba.optString("tempat", ""), ba.optString("hari", ""), ba.optString("tanggal_ttd", ""))
            .filter { it.isNotBlank() }.joinToString(", ")
        sheetRows.add(listOf("Tempat / Tgl", placeDate.ifBlank { "-" }, "", "Total Qty", doc.optInt("total_qty", 0)))
        sheetRows.add(emptyList())

        sheetRows.add(listOf("NO", "PLU", "NAMA BARANG", "MODEL", "SAT", "QTY", "KONV", "NO BATCH", "EXP DATE", "STATUS", "CATATAN"))
        for (i in 0 until rows.length()) {
            val r = rows.getJSONObject(i)
            val qtyVal: Any? = if (r.isNull("qty")) "-" else r.optInt("qty", 0)
            sheetRows.add(
                listOf(
                    r.optInt("id", i + 1),
                    r.optString("plu", "-"),
                    r.optString("name", "-"),
                    r.optString("model_name", "-"),
                    r.optString("unit", "-"),
                    qtyVal,
                    r.optString("conv", "-"),
                    r.optString("batch", "-"),
                    r.optString("exp_date", "-"),
                    r.optString("status", "CONFIRMED"),
                    r.optString("note", "-")
                )
            )
        }
        sheetRows.add(listOf("TOTAL", "", "", "", "", doc.optInt("total_qty", 0)))
        sheetRows.add(emptyList())

        val sigs = ba.optJSONObject("signatures") ?: JSONObject()
        val dibuat = sigs.optJSONObject("dibuat") ?: JSONObject()
        val disetujui = sigs.optJSONObject("disetujui") ?: JSONObject()
        val diterima = sigs.optJSONObject("diterima") ?: JSONObject()
        sheetRows.add(listOf("", "Dibuat Oleh,", "", "", "Disetujui Oleh,", "", "", "Diterima Oleh,"))
        sheetRows.add(emptyList())
        sheetRows.add(
            listOf(
                "",
                "( ${dibuat.optString("name", "").ifBlank { dibuat.optString("role", "Operator") }} )",
                "",
                "",
                "( ${disetujui.optString("name", "").ifBlank { disetujui.optString("role", "Supervisor") }} )",
                "",
                "",
                "( ${diterima.optString("name", "").ifBlank { diterima.optString("role", "Penerima") }} )"
            )
        )

        val sheetXml = buildString {
            append("""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>""")
            append("""<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>""")
            sheetRows.forEachIndexed { rIdx, rowList ->
                val rNum = rIdx + 1
                append("""<row r="$rNum">""")
                rowList.forEachIndexed { cIdx, v ->
                    if (v != null) {
                        val ref = "${colLetter(cIdx + 1)}$rNum"
                        if (v is Number) {
                            append("""<c r="$ref"><v>$v</v></c>""")
                        } else {
                            append("""<c r="$ref" t="inlineStr"><is><t>${escXml(v.toString())}</t></is></c>""")
                        }
                    }
                }
                append("</row>")
            }
            append("</sheetData></worksheet>")
        }

        val contentTypes = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
  <Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
</Types>""".trimIndent()

        val rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>
</Relationships>""".trimIndent()

        val workbook = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <sheets><sheet name="Berita Acara" sheetId="1" r:id="rId1"/></sheets>
</workbook>""".trimIndent()

        val wbRels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>
</Relationships>""".trimIndent()

        outFile.parentFile?.mkdirs()
        ZipOutputStream(FileOutputStream(outFile)).use { zos ->
            fun addEntry(name: String, content: String) {
                zos.putNextEntry(ZipEntry(name))
                zos.write(content.toByteArray(Charsets.UTF_8))
                zos.closeEntry()
            }
            addEntry("[Content_Types].xml", contentTypes)
            addEntry("_rels/.rels", rels)
            addEntry("xl/workbook.xml", workbook)
            addEntry("xl/_rels/workbook.xml.rels", wbRels)
            addEntry("xl/worksheets/sheet1.xml", sheetXml)
        }
    }
}
