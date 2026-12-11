package id.qualita.bacaretur4t

import android.graphics.Bitmap
import android.graphics.Color
import android.util.Base64
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.util.Locale
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

object Form4tMetadataExtractor {

    private val HEADER_FIELDS = listOf(
        "nomor_tpp" to listOf("NOMOR TPP", "NO TPP", "NO. TPP"),
        "nama_wh" to listOf("NAMA WH", "NAMA.WH", "WAREHOUSE"),
        "tgl_retur" to listOf("TGL. RETUR", "TGL RETUR", "TANGGAL RETUR"),
        "telepon" to listOf("TELEPON", "TELP", "NO TELP"),
        "jam_cetak" to listOf("JAM CETAK", "WAKTU CETAK")
    )

    private val INDONESIAN_DAYS = listOf("SENIN", "SELASA", "RABU", "KAMIS", "JUMAT", "JUM'AT", "SABTU", "MINGGU")

    fun cleanValue(raw: String): String {
        val cleaned = raw.trim()
            .replace(Regex("^[\\s:;=\"'!|\\-]+"), "")
            .replace(Regex("[\\s:;=\"'!|\\-]+$"), "")
            .trim()
        if (cleaned.isEmpty() || !Regex("[A-Za-z0-9]").containsMatchIn(cleaned)) return ""
        return cleaned
    }

    fun extractMetadata(bitmap: Bitmap?, boxes: List<OcrBox>): JSONObject {
        val out = BeritaAcaraSchema.defaultJson()
        if (boxes.isEmpty()) return out

        val imgH = bitmap?.height?.toFloat() ?: (boxes.maxOfOrNull { it.ymax } ?: 1600f)
        val colHdrs = boxes.filter { b ->
            val up = b.text.uppercase(Locale.ROOT)
            up.contains("PLU") || up.contains("NAMA BARANG") || up.contains("QTY") || up.contains("KONVERSI")
        }
        val topY = colHdrs.minOfOrNull { it.ymin } ?: (imgH * 0.25f)

        val footerAnchors = boxes.filter { b ->
            Regex("\\b(TOTAL|DIBUAT|DISETUJUI|DITERIMA|MENGETAHUI|DIPERIKSA)\\b")
                .containsMatchIn(b.text.uppercase(Locale.ROOT))
        }
        val botY = (footerAnchors.minOfOrNull { it.ymin } ?: (imgH * 0.78f)) - 8f

        val prodLineRe = Regex("(?:SARI\\s*(?:ROTI|KUE)|;\\s*(?:BAG|PCS)\\b)", RegexOption.IGNORE_CASE)
        val headerBoxes = boxes.filter { it.ymax <= topY + 12f && !prodLineRe.containsMatchIn(it.text) }
        val footerBoxes = boxes.filter { it.ymin >= max(topY + 40f, botY) }

        // 1. Header fields
        for (b in headerBoxes) {
            val up = b.text.uppercase(Locale.ROOT)
            for ((key, keywords) in HEADER_FIELDS) {
                if (out.getString(key).isNotEmpty()) continue
                val kw = keywords.firstOrNull { up.contains(it) } ?: continue
                val idx = up.indexOf(kw)
                val inlineVal = cleanValue(b.text.substring(idx + kw.length))
                if (inlineVal.isNotEmpty()) {
                    out.put(key, inlineVal)
                    continue
                }
                val lineTol = max(14f, b.h * 0.85f)
                val peers = headerBoxes.filter { peer ->
                    peer !== b &&
                        abs(peer.yc - b.yc) <= lineTol &&
                        peer.xmin >= b.xmax - 18f &&
                        HEADER_FIELDS.none { (_, kws) -> kws.any { peer.text.uppercase(Locale.ROOT).contains(it) } }
                }.sortedBy { it.xmin }
                if (peers.isNotEmpty()) {
                    val joined = cleanValue(peers.joinToString(" ") { it.text })
                    if (joined.isNotEmpty()) out.put(key, joined)
                }
            }
        }
        if (out.getString("jam_cetak").isEmpty()) {
            for (b in headerBoxes) {
                val m = Regex("\\b(\\d{2}:\\d{2}:\\d{2})\\b").find(b.text)
                if (m != null) {
                    out.put("jam_cetak", m.groupValues[1])
                    break
                }
            }
        }

        // 2. Footer location/day/date
        for (b in footerBoxes.sortedWith(compareBy({ it.ymin }, { it.xmin }))) {
            val txt = b.text.trim()
            val up = txt.uppercase(Locale.ROOT)
            if (txt.isEmpty() || (txt.startsWith("(") && txt.endsWith(")"))) continue
            if (listOf("DIBUAT", "DISETUJUI", "DITERIMA", "DIPERIKSA", "MENGETAHUI", "TOTAL").any { up.contains(it) }) continue
            val dayHit = INDONESIAN_DAYS.firstOrNull { Regex("\\b$it\\b").containsMatchIn(up) }
            val dateMatch = Regex("(\\d{1,2}\\s*(?:[/\\-]\\s*\\d{1,2}\\s*(?:[/\\-]\\s*\\d{2,4})?|[A-Za-z]{3,12}\\s+\\d{4}))").find(txt)
            val commaMatch = Regex("^([A-Za-z][A-Za-z\\s.\\-]{1,28}),\\s*(.+)$").find(txt)
            if (commaMatch != null && (dayHit != null || dateMatch != null)) {
                val place = cleanValue(commaMatch.groupValues[1])
                if (place.isNotEmpty() && !place.contains("...")) out.put("tempat", place)
                if (dayHit != null) out.put("hari", dayHit.lowercase(Locale.ROOT).replaceFirstChar { it.titlecase() })
                if (dateMatch != null) out.put("tanggal_ttd", dateMatch.groupValues[1].trim())
                break
            }
        }

        // 3. Signature names & ink crop
        if (bitmap != null) {
            extractSignatures(bitmap, footerBoxes, out.getJSONObject("signatures"))
        }
        return out
    }

    private fun extractSignatures(bitmap: Bitmap, footerBoxes: List<OcrBox>, sigsOut: JSONObject) {
        val slotKeywords = mapOf(
            "dibuat" to listOf("DIBUAT"),
            "disetujui" to listOf("DISETUJUI", "MENGETAHUI", "DIPERIKSA"),
            "diterima" to listOf("DITERIMA")
        )
        data class HeaderAnchor(val slot: String, val xc: Float, val ymin: Float, val ymax: Float)

        val anchors = ArrayList<HeaderAnchor>()
        for (b in footerBoxes) {
            val up = b.text.uppercase(Locale.ROOT)
            for ((slot, kws) in slotKeywords) {
                if (kws.any { up.contains(it) } && anchors.none { it.slot == slot }) {
                    anchors.add(HeaderAnchor(slot, b.xc, b.ymin, b.ymax))
                }
            }
        }
        if (anchors.isEmpty()) return
        anchors.sortBy { it.xc }

        val w = bitmap.width
        val h = bitmap.height
        for (i in anchors.indices) {
            val a = anchors[i]
            val x1 = if (i == 0) 0 else ((anchors[i - 1].xc + a.xc) * 0.5f).roundToInt()
            val x2 = if (i == anchors.size - 1) w else ((a.xc + anchors[i + 1].xc) * 0.5f).roundToInt()
            val slotObj = sigsOut.getJSONObject(a.slot)

            val nameCand = footerBoxes.filter { b ->
                val up = b.text.uppercase(Locale.ROOT)
                b.xc in x1.toFloat()..x2.toFloat() &&
                    b.ymin > a.ymax + 20f &&
                    listOf("DIBUAT", "DISETUJUI", "DITERIMA", "TOTAL").none { up.contains(it) }
            }.minByOrNull { it.ymin }

            val y2 = if (nameCand != null) {
                val nm = nameCand.text.trim('(', ')', '[', ']', ' ')
                if (nm.isNotEmpty() && !Regex("^[._\\-\\s]+$").matches(nm)) {
                    slotObj.put("name", nm)
                }
                min(h, max((a.ymax + 24f).roundToInt(), (nameCand.ymin - 4f).roundToInt()))
            } else {
                min(h, (a.ymax + 165f).roundToInt())
            }

            val y1 = max(0, (a.ymax + 6f).roundToInt())
            val mx = max(8, ((x2 - x1) * 0.08f).roundToInt())
            if (y2 - y1 >= 24 && (x2 - mx) - (x1 + mx) >= 30) {
                val region = ImagePreprocessor.cropSafe(bitmap, y1, x1 + mx, y2, x2 - mx)
                val pngDataUrl = cropSignatureInkPng(region)
                region.recycle()
                if (pngDataUrl.isNotEmpty()) slotObj.put("image_data", pngDataUrl)
            }
        }
    }

    private fun cropSignatureInkPng(region: Bitmap): String {
        val w = region.width
        val h = region.height
        val pixels = IntArray(w * h)
        region.getPixels(pixels, 0, w, 0, 0, w, h)

        val luma = IntArray(w * h)
        val sorted = IntArray(w * h)
        for (i in pixels.indices) {
            val c = pixels[i]
            val g = (0.299f * Color.red(c) + 0.587f * Color.green(c) + 0.114f * Color.blue(c)).roundToInt()
            luma[i] = g
            sorted[i] = g
        }
        sorted.sort()
        val p75 = sorted[(sorted.size * 0.75).toInt().coerceIn(0, sorted.size - 1)]
        val p95 = sorted[(sorted.size * 0.95).toInt().coerceIn(0, sorted.size - 1)]
        val p01 = sorted[(sorted.size * 0.01).toInt().coerceIn(0, sorted.size - 1)]
        if (p75 < 135 || (p95 - p01) < 35) return ""

        val thresh = max(60, (p75 * 0.72f).roundToInt())
        var inkCount = 0
        var minX = w
        var maxX = 0
        var minY = h
        var maxY = 0
        val mask = BooleanArray(w * h)

        for (y in 4 until h - 4) {
            for (x in 4 until w - 4) {
                val idx = y * w + x
                if (luma[idx] < thresh) {
                    mask[idx] = true
                    inkCount++
                    if (x < minX) minX = x
                    if (x > maxX) maxX = x
                    if (y < minY) minY = y
                    if (y > maxY) maxY = y
                }
            }
        }

        val ratio = inkCount.toFloat() / max(1, w * h).toFloat()
        if (inkCount < 35 || ratio < 0.004f || ratio > 0.18f) return ""
        if (maxX - minX < 16 || maxY - minY < 8) return ""

        val x1 = max(0, minX - 6)
        val y1 = max(0, minY - 6)
        val x2 = min(w, maxX + 7)
        val y2 = min(h, maxY + 7)
        val sw = x2 - x1
        val sh = y2 - y1
        val outBmp = Bitmap.createBitmap(sw, sh, Bitmap.Config.ARGB_8888)
        val outPx = IntArray(sw * sh)
        for (yy in 0 until sh) {
            for (xx in 0 until sw) {
                val srcIdx = (y1 + yy) * w + (x1 + xx)
                outPx[yy * sw + xx] = if (mask[srcIdx]) Color.argb(255, 20, 24, 38) else Color.TRANSPARENT
            }
        }
        outBmp.setPixels(outPx, 0, sw, 0, 0, sw, sh)
        val baos = ByteArrayOutputStream()
        outBmp.compress(Bitmap.CompressFormat.PNG, 100, baos)
        outBmp.recycle()
        return "data:image/png;base64," + Base64.encodeToString(baos.toByteArray(), Base64.NO_WRAP)
    }
}
