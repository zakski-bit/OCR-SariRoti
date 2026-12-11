package id.qualita.bacaretur4t

import android.graphics.Bitmap
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.util.Locale
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

object Form4tParser {

    private val HEADER_KWS = listOf(
        "FORM 4T", "NOMOR", "NAMA WH", "NAMA.WH", "TGL", "TELEPON",
        "JAMCETAK", "JAM CETAK", "JAM COTAK", "HALAMAN", "SAT QTY",
        "PLU", "NAMA BARANG", "NAMABARANG", "BARANG", "NO BATCH", "NO EATCH", "BATCH",
        "EXP DATE", "EXPDATE", "QTY", "KONVERSI", "ONVERSI",
        "EST RP", "ESTRP", "MUSNAH", "MJSNAH", "KETERANGAN", "4T/FRM", "WARSAN"
    )
    private val PRODUCT_START_RE = Regex("^(?:[0-9Iil|]{3,6}\\s+)?(?:SARI|SAR1|BARI)\\s*(?:ROTI|ROT1|KUE)", RegexOption.IGNORE_CASE)
    private val CLIPPED_PRODUCT_RE = Regex(
        "(?:TAWAR|SOBEK|KASUR|SISIR|WAFFLE|DORAYAKI|BAMKUHEN|CHEESE\\s*CAKE|" +
            "COKLAT|COKELAT|KEJU|SRIKAYA|GANDUM|CREAMY|CHOCO|MILKY|STRAWBERRY|" +
            "DOUBLE\\s*SOFT|KLASIK|KUPAS|ZUPERCRM|ZPR|SPECIAL|SPC\\s*JUMBO)" +
            "|\\b\\d{2,3}G\\b\\s*[;:,]?\\s*(?:BAG|BA|PCS)?",
        RegexOption.IGNORE_CASE
    )
    private val KONV_MARK_RE = Regex("^(?:1[*xX·.#+]+|1\\s*[*xX·.#+]\\s*1|\\d+\\s*[*xX·.#+]\\s*\\d+)$")
    private val FOOTER_RE = Regex("\\b(TOTAL|SUBTOTAL|DITERIMA|DISETUJUI|MENGETAHUI|DIBUAT|DIPERIKSA|SENIN|SELASA|RABU|KAMIS|JUMAT|SABTU|MINGGU|BOGOR|CIKARANG)\\b")
    private val LEADING_PLU_RE = Regex("^\\s*([0-9Iil|]{3,6})\\s+(.*)$")

    private fun isHeaderOrFooterText(text: String): Boolean {
        val u = text.uppercase(Locale.ROOT).trim()
        if (u.isEmpty()) return true
        if (HEADER_KWS.any { u.contains(it) }) return true
        if (FOOTER_RE.containsMatchIn(u)) return true
        if (Regex("^\\d{2}:\\d{2}:\\d{2}$").matches(u)) return true
        return false
    }

    private fun cleanPluDigits(raw: String): String {
        val fixed = raw.replace('I', '1').replace('i', '1').replace('l', '1').replace('|', '1')
        return fixed.filter { it.isDigit() }
    }

    /**
     * Monotonic DP sequence aligner between ordered product rows P[0..N-1] and Qty boxes Q[0..M-1].
     * Prevents adjacent rows from swapping Qty on tilted or folded receipts.
     */
    fun monotonicAlignQty(prodYcs: List<Float>, qtyBoxes: List<OcrBox>, pitch: Float): Map<Int, OcrBox> {
        val n = prodYcs.size
        val m = qtyBoxes.size
        if (n == 0 || m == 0) return emptyMap()

        val minDy = -max(34f, 1.85f * pitch)
        val maxDy = max(28f, 1.50f * pitch)
        val negInf = -1e9f
        val matchReward = 80f

        val dp = Array(n) { FloatArray(m) { negInf } }
        val backI = Array(n) { IntArray(m) { -1 } }
        val backJ = Array(n) { IntArray(m) { -1 } }

        for (i in 0 until n) {
            for (j in 0 until m) {
                val dy = qtyBoxes[j].yc - prodYcs[i]
                if (dy < minDy || dy > maxDy) continue
                var best = matchReward - 0.02f * abs(dy) - 2f * i - 2f * j
                var pI = -1
                var pJ = -1

                val iStart = max(0, i - 5)
                val jStart = max(0, j - 5)
                for (ip in iStart until i) {
                    val rowGap = i - ip
                    for (jp in jStart until j) {
                        if (dp[ip][jp] <= negInf / 2f) continue
                        val dyPrev = qtyBoxes[jp].yc - prodYcs[ip]
                        val jump = abs(dy - dyPrev)
                        if (jump > max(10f, 0.72f * pitch * rowGap)) continue
                        val cand = dp[ip][jp] + matchReward - 2f * jump - 4f * (rowGap - 1) - 5f * (j - jp - 1) - 0.02f * abs(dy)
                        if (cand > best) {
                            best = cand
                            pI = ip
                            pJ = jp
                        }
                    }
                }
                dp[i][j] = best
                backI[i][j] = pI
                backJ[i][j] = pJ
            }
        }

        var bestEnd = negInf
        var endI = -1
        var endJ = -1
        for (i in 0 until n) {
            for (j in 0 until m) {
                if (dp[i][j] > negInf / 2f) {
                    val score = dp[i][j] - 0.5f * ((n - 1 - i) + (m - 1 - j))
                    if (score > bestEnd) {
                        bestEnd = score
                        endI = i
                        endJ = j
                    }
                }
            }
        }

        val map = HashMap<Int, OcrBox>()
        var ci = endI
        var cj = endJ
        while (ci >= 0 && cj >= 0) {
            map[ci] = qtyBoxes[cj]
            val ni = backI[ci][cj]
            val nj = backJ[ci][cj]
            ci = ni
            cj = nj
        }
        return map
    }

    fun parseDocument(
        docId: String,
        filename: String,
        bitmap: Bitmap?,
        boxes: List<OcrBox>,
        ocrEngine: OnnxOcrEngine?,
        catalog: CatalogMatcher,
        cropsDir: File? = null
    ): JSONObject {
        val imgW = bitmap?.width?.toFloat() ?: 900f
        val imgH = bitmap?.height?.toFloat() ?: 1600f
        if (cropsDir != null && !cropsDir.exists()) cropsDir.mkdirs()

        // 1. Locate table column header band strictly so header text NEVER leaks into body rows
        val allHdrCandidates = boxes.filter { b ->
            val u = b.text.uppercase(Locale.ROOT)
            u.contains("PLU") || u.contains("NAMA BARANG") || u.contains("NAMABARANG") ||
                u.contains("NO BATCH") || u.contains("NO EATCH") || u.contains("EXP DATE") ||
                Regex("\\bQTY\\b").containsMatchIn(u) || u.contains("ONVERSI") || u.contains("EST RP")
        }
        val colHdrs = if (allHdrCandidates.isNotEmpty()) {
            val ys = allHdrCandidates.map { it.yc }.sorted()
            val medY = ys[ys.size / 2]
            allHdrCandidates.filter { abs(it.yc - medY) <= 45f }
        } else {
            emptyList()
        }
        // Use the BOTTOM (ymax) of the header row so typo'd header words on the same line are strictly excluded!
        val headerBottomY = colHdrs.maxOfOrNull { it.ymax } ?: 0f

        val footerBoxes = boxes.filter { b ->
            FOOTER_RE.containsMatchIn(b.text.uppercase(Locale.ROOT)) &&
                b.yc > (if (headerBottomY > 0f) headerBottomY + 40f else imgH * 0.25f)
        }
        val footerYmin = footerBoxes.minOfOrNull { it.ymin } ?: imgH

        val bodyBoxes = boxes.filter { b ->
            !isHeaderOrFooterText(b.text) &&
                (headerBottomY <= 0f || b.yc > headerBottomY + 4f) &&
                b.yc < footerYmin
        }

        // 2. Left-side product + PLU boxes (NO generic `length >= 8` rule that pulls non-bread text!)
        val leftBoxes = bodyBoxes.filter { it.xc <= imgW * 0.54f }.sortedBy { it.yc }
        val rawAnchors = leftBoxes.filter {
            PRODUCT_START_RE.containsMatchIn(it.text) ||
                CLIPPED_PRODUCT_RE.containsMatchIn(it.text) ||
                Regex("^\\s*[0-9Iil|]{3,6}\\s*$").matches(it.text.trim())
        }

        val diffs = (0 until max(0, rawAnchors.size - 1))
            .map { rawAnchors[it + 1].yc - rawAnchors[it].yc }
            .filter { it in 8f..120f }
            .sorted()
        val pitch = if (diffs.isNotEmpty()) diffs[diffs.size / 2] else 28f

        val prodAnchors = ArrayList<OcrBox>()
        for (a in rawAnchors) {
            if (prodAnchors.isNotEmpty()) {
                val gap = a.yc - prodAnchors.last().yc
                if (gap > max(120f, pitch * 3.2f) && !PRODUCT_START_RE.containsMatchIn(a.text) && !CLIPPED_PRODUCT_RE.containsMatchIn(a.text)) {
                    break
                }
            }
            prodAnchors.add(a)
        }
        val rowThresh = max(6f, pitch * 0.44f)

        val prodClustersRaw = ArrayList<MutableList<OcrBox>>()
        for (b in prodAnchors) {
            if (prodClustersRaw.isEmpty()) {
                prodClustersRaw.add(mutableListOf(b))
            } else {
                val prevYc = prodClustersRaw.last().map { it.yc }.average().toFloat()
                if (abs(b.yc - prevYc) <= rowThresh) {
                    prodClustersRaw.last().add(b)
                } else {
                    prodClustersRaw.add(mutableListOf(b))
                }
            }
        }

        // Keep ONLY genuine product rows + handwritten addendum pairs below last printed row (before signature footer)
        val prodClusters = prodClustersRaw.filter { cl ->
            val joined = cl.sortedBy { it.xmin }.joinToString(" ") { it.text }.trim()
            !isHeaderOrFooterText(joined) && (
                PRODUCT_START_RE.containsMatchIn(joined) ||
                    CLIPPED_PRODUCT_RE.containsMatchIn(joined) ||
                    Regex("\\b\\d{5,6}\\b").containsMatchIn(joined)
                )
        }.toMutableList()

        val addendumRowIndices = HashSet<Int>()
        val lastPrintedYc = prodClusters.lastOrNull()?.map { it.yc }?.average()?.toFloat() ?: 0f
        if (lastPrintedYc > 0f && footerYmin > lastPrintedYc + 8f) {
            val addendumYMax = min(footerYmin, lastPrintedYc + max(240f, pitch * 8f))
            val rightNumericAdd = bodyBoxes.filter { b ->
                b.xc > imgW * 0.54f && b.yc in (lastPrintedYc + 8f)..addendumYMax && Regex("\\d").containsMatchIn(b.text)
            }
            val addendumLeft = leftBoxes.filter { b ->
                b.yc in (lastPrintedYc + max(12f, pitch * 0.6f))..addendumYMax &&
                    b.text.replace(Regex("[^A-Za-z0-9]"), "").length >= 3
            }
            val addClusters = ArrayList<MutableList<OcrBox>>()
            for (b in addendumLeft) {
                if (addClusters.isEmpty()) {
                    addClusters.add(mutableListOf(b))
                } else {
                    val prevYc = addClusters.last().map { it.yc }.average().toFloat()
                    if (abs(b.yc - prevYc) <= rowThresh) {
                        addClusters.last().add(b)
                    } else {
                        addClusters.add(mutableListOf(b))
                    }
                }
            }
            for (cl in addClusters) {
                val clYc = cl.map { it.yc }.average().toFloat()
                val joined = cl.sortedBy { it.xmin }.joinToString(" ") { it.text }.trim()
                val hasRightNum = rightNumericAdd.any { abs(it.yc - clYc) <= max(14f, pitch * 0.75f) }
                if (hasRightNum || joined.length >= 5) {
                    addendumRowIndices.add(prodClusters.size)
                    prodClusters.add(cl)
                }
            }
        }

        // 3. Strict Qty vs Konversi X-boundary detection (prevents Konversi '1' from leaking into Qty!)
        val hdrQty = colHdrs.firstOrNull { Regex("\\bQTY\\b").containsMatchIn(it.text.uppercase(Locale.ROOT)) }
        val hdrKonv = colHdrs.firstOrNull {
            val u = it.text.uppercase(Locale.ROOT)
            u.contains("ONVERSI") || u.contains("KONV")
        }

        val rightBoxes = bodyBoxes.filter { it.xc > imgW * 0.50f }
        val konvMarkers = ArrayList<OcrBox>()
        for (b in rightBoxes) {
            val t = b.text.trim()
            if (KONV_MARK_RE.matches(t) && b.xc > imgW * 0.58f) {
                konvMarkers.add(b)
            }
        }
        // Also detect adjacent '1' + '1' Konversi pairs (e.g. '1' separated by 15..95px from second '1')
        if (konvMarkers.size < 3) {
            val ones = rightBoxes.filter {
                val t = it.text.trim()
                (t == "1" || t == "1." || t == "1*") && it.xc > imgW * 0.60f
            }
            for (a in ones) {
                if (ones.any { c -> c !== a && abs(a.yc - c.yc) <= 0.48f * pitch && (c.xmin - a.xmin) in 14f..98f }) {
                    konvMarkers.add(a)
                }
            }
        }

        val maxProdXmax = prodClusters.maxOfOrNull { cl -> cl.maxOf { it.xmax } } ?: (imgW * 0.48f)
        val konvMarkerLeft = if (konvMarkers.isNotEmpty()) {
            val xs = konvMarkers.map { it.xmin }.sorted()
            xs[xs.size / 2]
        } else {
            null
        }
        // Hard left edge of Konversi column
        val xKonvLeft = when {
            hdrKonv != null && konvMarkerLeft != null -> min(hdrKonv.xmin, konvMarkerLeft)
            hdrKonv != null -> hdrKonv.xmin
            konvMarkerLeft != null -> konvMarkerLeft
            hdrQty != null -> hdrQty.xc + imgW * 0.085f
            else -> imgW * 0.96f
        }

        // Dynamic Qty column center when QTY header is clipped (e.g. 2-box ROI crop)
        val qtyCenterX = if (hdrQty != null) {
            hdrQty.xc
        } else {
            val numBand = rightBoxes.filter { b ->
                val t = b.text.trim()
                b.xmin >= maxProdXmax - 8f &&
                    b.xmax <= xKonvLeft - 2f &&
                    t.length in 1..4 &&
                    t.any { it.isDigit() } &&
                    !KONV_MARK_RE.matches(t)
            }.map { it.xc }.sorted()
            if (numBand.isNotEmpty()) numBand[numBand.size / 2] else ((maxProdXmax + xKonvLeft) * 0.5f)
        }

        val qtyXMin = if (hdrQty != null) (hdrQty.xmin - imgW * 0.045f) else max(maxProdXmax - 6f, qtyCenterX - imgW * 0.12f)
        val qtyXMax = min(qtyCenterX + imgW * 0.09f, xKonvLeft - 4f)

        val konvPool = rightBoxes.filter { b ->
            b.xmin >= xKonvLeft - 6f && (
                KONV_MARK_RE.matches(b.text.trim()) ||
                    b.text.trim() in listOf("1", "1.", "1*", "1#", "1+")
                )
        }

        val qtyCandidates = rightBoxes.filter { b ->
            val t = b.text.trim()
            b.xc in qtyXMin..qtyXMax &&
                b.xmax <= xKonvLeft - 2f &&
                b.h <= max(46f, pitch * 1.55f) &&
                !KONV_MARK_RE.matches(t) &&
                !t.contains("*") &&
                t.any { it.isDigit() }
        }.sortedBy { it.yc }

        val prodYcs = prodClusters.map { cl -> cl.map { it.yc }.average().toFloat() }
        val alignedQtyMap = monotonicAlignQty(prodYcs, qtyCandidates, pitch)

        val rowsArr = JSONArray()
        var totalQty = 0
        var quarCount = 0

        for ((idx, cluster) in prodClusters.withIndex()) {
            val rowNo = idx + 1
            val sortedCluster = cluster.sortedBy { it.xmin }
            val rowYMin = cluster.minOf { it.ymin }
            val rowYMax = cluster.maxOf { it.ymax }
            val rowYc = cluster.map { it.yc }.average().toFloat()

            // Separate geometric left PLU box cleanly from product name boxes
            val pluBoxes = sortedCluster.filter {
                it.xc < imgW * 0.16f && Regex("^[0-9Iil|]{3,6}$").matches(it.text.trim())
            }
            val nameBoxes = sortedCluster.filter { it !in pluBoxes }

            var pluHint = pluBoxes.joinToString("") { cleanPluDigits(it.text) }
            var namePart = nameBoxes.joinToString(" ") { it.text }.trim()

            // Also strip leading 3..6 digit PLU glued to front of name string (e.g. '672 SARI ROTI...')
            val mPlu = LEADING_PLU_RE.find(namePart)
            if (mPlu != null) {
                val leadDigits = cleanPluDigits(mPlu.groupValues[1])
                if (leadDigits.length in 3..6) {
                    if (pluHint.isEmpty()) pluHint = leadDigits
                    namePart = mPlu.groupValues[2].trim()
                }
            }
            // Strip trailing unit noise (; BAG / : PCS) before matching
            val cleanNameForMatch = namePart
                .replace(Regex("[:;,\\s.]+\\b(BAG|BA|EAG|PCS|BOX|CTN)\\b.*$", RegexOption.IGNORE_CASE), "")
                .trim()

            val catRes = catalog.match(pluHint, cleanNameForMatch.ifEmpty { namePart })
            var finalPlu = if (catRes.pluMismatch && pluHint.isNotEmpty()) pluHint else (catRes.item?.plu ?: pluHint.ifEmpty { "-" })
            var finalName = catRes.item?.name ?: cleanNameForMatch.ifEmpty { namePart.ifEmpty { "-" } }
            val printedUnit = Regex("[:;,\\s.]+\\b(PCS|BAG|BOX|CTN)\\b", RegexOption.IGNORE_CASE)
                .find(namePart)?.groupValues?.get(1)?.uppercase(Locale.ROOT)
            var finalUnit = printedUnit ?: (catRes.item?.unit ?: "BAG")

            val rowKonvBoxes = konvPool.filter { abs(it.yc - rowYc) <= max(10f, pitch * 0.50f) }
            var finalConv = if (rowKonvBoxes.isNotEmpty()) "1 * 1" else (catRes.item?.standardConv ?: "-")

            // Extract Batch ('PRG ...') and Exp Date on the same horizontal row band
            val rowRightMisc = rightBoxes.filter { b ->
                abs(b.yc - rowYc) <= max(11f, pitch * 0.52f) && b !in rowKonvBoxes
            }.sortedBy { it.xmin }
            val dateRe = Regex("\\d{1,2}[/-](?:JAN|FEB|MAR|APR|MEI|MAY|JUN|JUL|AGU|AUG|SEP|OKT|OCT|NOV|DES|DEC|\\d{2})[/-]\\d{2,4}", RegexOption.IGNORE_CASE)
            val batchBox = rowRightMisc.firstOrNull { it.text.uppercase(Locale.ROOT).contains("PRG") }
            val expBox = rowRightMisc.firstOrNull { b -> b !== batchBox && dateRe.containsMatchIn(b.text) }
            val finalBatch = batchBox?.text?.trim()?.ifEmpty { "-" } ?: "-"
            val finalExp = expBox?.text?.trim()?.ifEmpty { "-" } ?: "-"

            val matchedQtyBox = alignedQtyMap[idx]
            var qtyVal: Int? = null
            var qtyConf = matchedQtyBox?.conf ?: 0f
            var qtyMargin = 1.0f
            var qtyHasNoise = false
            val cands = ArrayList<Int>()
            val confs = ArrayList<Double>()

            if (matchedQtyBox != null) {
                val rawQt = matchedQtyBox.text.trim()
                if (Regex("^\\d{1,4}$").matches(rawQt)) {
                    val parsed = rawQt.toIntOrNull()
                    if (parsed != null && parsed in 1..9999) {
                        qtyVal = parsed
                        cands.add(parsed)
                        confs.add(qtyConf.toDouble())
                    }
                } else {
                    // Contains non-digit noise (e.g. 'B2', 'BO', '1-') -> NEVER auto-confirm; force Stage-2!
                    qtyHasNoise = true
                    qtyConf = min(qtyConf, 0.55f)
                    val mapped = rawQt.uppercase(Locale.ROOT)
                        .replace('B', '8').replace('O', '0').replace('D', '0').replace('Q', '0')
                        .replace('S', '5').replace('I', '1').replace('L', '1').replace('Z', '2')
                        .filter { it.isDigit() }
                    val candInt = mapped.toIntOrNull()
                    if (candInt != null && candInt in 1..9999) {
                        cands.add(candInt)
                        confs.add(qtyConf.toDouble())
                    }
                }
            }

            // Clamp Qty crop strictly left of Konversi column so Stage-2 never sees Konversi '1'
            val rawCx1 = ((matchedQtyBox?.xmin ?: (qtyCenterX - 34f)) - 4f).roundToInt()
            val rawCx2 = ((matchedQtyBox?.xmax ?: (qtyCenterX + 30f)) + 4f).roundToInt()
            val cx1 = max(0, rawCx1)
            val cx2 = min(rawCx2, (xKonvLeft - 4f).roundToInt().coerceAtLeast(cx1 + 12))
            val cy1 = ((matchedQtyBox?.ymin ?: rowYMin) - 3f).roundToInt()
            val cy2 = ((matchedQtyBox?.ymax ?: rowYMax) + 3f).roundToInt()

            var qtyCropUrl = ""
            var rowCropUrl = ""
            if (bitmap != null && cropsDir != null) {
                try {
                    val rowCrop = ImagePreprocessor.cropSafe(
                        bitmap,
                        (rowYMin - 5f).roundToInt(),
                        0,
                        (rowYMax + 5f).roundToInt(),
                        bitmap.width
                    )
                    val rowFileName = String.format(Locale.US, "row_%02d.jpg", rowNo)
                    FileOutputStream(File(cropsDir, rowFileName)).use { fos ->
                        rowCrop.compress(Bitmap.CompressFormat.JPEG, 88, fos)
                    }
                    rowCrop.recycle()
                    rowCropUrl = "assets/crops/$docId/$rowFileName"

                    if (cx2 - cx1 >= 8 && cy2 - cy1 >= 8) {
                        val qtyRaw = ImagePreprocessor.cropSafe(bitmap, cy1, cx1, cy2, cx2)
                        val rawName = String.format(Locale.US, "qty_raw_%02d.png", rowNo)
                        FileOutputStream(File(cropsDir, rawName)).use { fos ->
                            qtyRaw.compress(Bitmap.CompressFormat.PNG, 100, fos)
                        }
                        val qty2x = Bitmap.createScaledBitmap(
                            qtyRaw,
                            min(320, qtyRaw.width * 2),
                            min(160, qtyRaw.height * 2),
                            true
                        )
                        val uiName = String.format(Locale.US, "qty_%02d.png", rowNo)
                        FileOutputStream(File(cropsDir, uiName)).use { fos ->
                            qty2x.compress(Bitmap.CompressFormat.PNG, 100, fos)
                        }
                        if (qty2x !== qtyRaw) qty2x.recycle()
                        qtyRaw.recycle()
                        qtyCropUrl = "assets/crops/$docId/$uiName"
                    }
                } catch (_: Exception) {
                    // Non-fatal crop save error
                }
            }

            // Stage-2 ONNX Re-OCR (SVTR-Adapter + Vision-CRNN) when Qty is uncertain or missing
            if (bitmap != null && ocrEngine != null && (qtyVal == null || qtyHasNoise || qtyConf < 0.88f)) {
                if (cx2 - cx1 >= 8 && cy2 - cy1 >= 8) {
                    val crop = ImagePreprocessor.cropSafe(bitmap, cy1, cx1, cy2, cx2)
                    val svtr = ocrEngine.recognizeDigitsSvtrAdapter(crop)
                    val vision = ocrEngine.recognizeDigitsVisionCrnn(crop)
                    crop.recycle()

                    val svNum = svtr.text.toIntOrNull()?.takeIf { it > 0 }
                    val visNum = vision.text.toIntOrNull()?.takeIf { it > 0 }
                    val stage1Num = qtyVal
                    if (svNum != null && svtr.conf >= 0.60f) {
                        if (!cands.contains(svNum)) {
                            cands.add(svNum)
                            confs.add(svtr.conf.toDouble())
                        }
                        if (qtyVal == null || svtr.conf > qtyConf) {
                            qtyVal = svNum
                            qtyConf = svtr.conf
                            qtyMargin = svtr.margin
                        }
                    }
                    if (visNum != null && vision.conf >= 0.55f && !cands.contains(visNum)) {
                        cands.add(visNum)
                        confs.add(vision.conf.toDouble())
                        if (qtyVal == null) {
                            qtyVal = visNum
                            qtyConf = vision.conf
                            qtyMargin = vision.margin
                        }
                    }
                    // Unanimous multi-model agreement boost (stops correctly read Qty from over-quarantining)
                    val s1AgreesSv = stage1Num != null && !qtyHasNoise && svNum == stage1Num && svtr.conf >= 0.70f
                    val svAgreesVis = svNum != null && visNum == svNum && svtr.conf >= 0.72f && vision.conf >= 0.65f
                    if (s1AgreesSv || svAgreesVis) {
                        qtyVal = svNum ?: stage1Num
                        qtyConf = max(qtyConf, 0.92f)
                        qtyMargin = max(qtyMargin, 0.25f)
                        qtyHasNoise = false
                    }
                }
            }

            // Track-2 HTR Fallback Router (Zero Degradation on Track-1 Dot-Matrix)
            val isAddendum = addendumRowIndices.contains(idx)
            var htrUsed = false
            var htrNote: String? = null
            if (bitmap != null && ocrEngine != null) {
                val nMinX = (cluster.minOf { it.xmin }.toInt() - 6).coerceIn(0, max(0, bitmap.width - 2))
                val nMaxX = (cluster.maxOf { it.xmax }.toInt() + 6).coerceIn(nMinX + 2, bitmap.width)
                val nMinY = (rowYMin.toInt() - 4).coerceIn(0, max(0, bitmap.height - 2))
                val nMaxY = (rowYMax.toInt() + 4).coerceIn(nMinY + 2, bitmap.height)
                val nameCrop = ImagePreprocessor.cropSafe(bitmap, nMinY, nMinX, nMaxY, nMaxX)
                val qtyCrop = if (cx2 - cx1 >= 8 && cy2 - cy1 >= 8) {
                    ImagePreprocessor.cropSafe(bitmap, cy1, cx1, cy2, cx2)
                } else null

                val penName = ocrEngine.isLikelyBallpointHandwriting(nameCrop)
                val penQty = qtyCrop?.let { ocrEngine.isLikelyBallpointHandwriting(it) } ?: false
                val catFailed = catRes.item == null || catRes.score < 0.62
                val triggerLine = isAddendum || penName || catFailed || qtyConf < 0.78f
                val triggerQty = isAddendum || penQty || qtyVal == null || qtyConf < 0.78f

                if (triggerLine) {
                    val htrLine = ocrEngine.recognizeHandwrittenLine(nameCrop)
                    if (htrLine != null && htrLine.text.length >= 3 && htrLine.conf >= 0.30f) {
                        val reMatch = catalog.match(pluHint, htrLine.text)
                        if (reMatch.item != null && reMatch.score >= 0.62) {
                            finalPlu = reMatch.item.plu
                            finalName = reMatch.item.name
                            finalUnit = reMatch.item.unit
                            if (finalConv == "-") finalConv = reMatch.item.standardConv
                        } else if (isAddendum || penName || finalName == "-") {
                            finalName = htrLine.text
                        }
                        htrUsed = true
                    }
                }
                if (triggerQty && qtyCrop != null) {
                    val htrDig = ocrEngine.recognizeHandwrittenDigits(qtyCrop)
                    val dVal = htrDig?.text?.toIntOrNull()?.takeIf { it in 1..9999 }
                    if (dVal != null && (htrDig.conf >= 0.30f || qtyVal == null)) {
                        qtyVal = dVal
                        qtyConf = max(qtyConf, htrDig.conf)
                        if (!cands.contains(dVal)) {
                            cands.add(0, dVal)
                            confs.add(0, htrDig.conf.toDouble())
                        }
                        htrUsed = true
                    }
                }
                nameCrop.recycle()
                qtyCrop?.recycle()

                if (htrUsed || isAddendum || penName || penQty) {
                    htrUsed = true
                    htrNote = "Terdeteksi tulisan tangan (HTR) — perlu cek"
                }
            } else if (isAddendum) {
                htrUsed = true
                htrNote = "Terdeteksi tulisan tangan (HTR) — perlu cek"
            }

            val catalogAmbig = catRes.item != null && !catRes.matchedByPlu && catRes.margin < 0.06 && catRes.score < 0.90
            val needsCheck = htrUsed || qtyVal == null || (qtyHasNoise && qtyConf < 0.88f) || qtyConf < 0.86f || qtyMargin < 0.15f || catalogAmbig || catRes.pluMismatch || (catRes.item == null && pluHint.isEmpty())
            val status = if (needsCheck) "QUARANTINE_REVIEW" else "CONFIRMED"
            if (qtyVal != null) totalQty += qtyVal
            if (needsCheck) quarCount++

            rowsArr.put(JSONObject().apply {
                put("id", rowNo)
                put("row_id", rowNo)
                put("plu", finalPlu)
                put("name", finalName)
                put("model_name", "-")
                put("unit", finalUnit)
                if (qtyVal == null) put("qty", JSONObject.NULL) else put("qty", qtyVal)
                put("conv", finalConv)
                put("batch", finalBatch)
                put("exp_date", finalExp)
                put("keterangan", "-")
                put("conf", String.format(Locale.US, "%.1f%%", (qtyConf.coerceIn(0f, 1f)) * 100f))
                put("status", status)
                put("htr_used", htrUsed)
                put("candidates", JSONArray(cands))
                put("confs", JSONArray(confs))
                put("qty_crop_url", qtyCropUrl)
                put("row_crop_url", rowCropUrl)
                put("note", htrNote ?: when {
                    catRes.pluMismatch -> "PLU tidak konsisten dengan nama produk — perlu cek"
                    qtyHasNoise && needsCheck -> "Qty mengandung karakter noise — perlu cek"
                    needsCheck -> "Perlu cek operator"
                    else -> "Terbaca jelas (Offline ONNX)"
                })
            })
        }

        val baMeta = Form4tMetadataExtractor.extractMetadata(bitmap, boxes)
        val docName = if (rowsArr.length() > 0) "Scan Offline (${rowsArr.length()} Baris)" else "Scan Form 4T (Kosong)"

        return JSONObject().apply {
            put("id", docId)
            put("doc_id", docId)
            put("name", docName)
            put("filename", filename)
            put("signature", baMeta.optString("jam_cetak").ifEmpty { "offline" })
            put("total_rows", rowsArr.length())
            put("total_qty", totalQty)
            put("quarantined_count", quarCount)
            put("berita_acara", baMeta)
            put("rows", rowsArr)
        }
    }
}
