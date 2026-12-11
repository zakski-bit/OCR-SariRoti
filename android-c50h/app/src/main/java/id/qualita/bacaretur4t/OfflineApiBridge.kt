package id.qualita.bacaretur4t

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.webkit.WebResourceRequest
import android.webkit.WebResourceResponse
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayInputStream
import java.io.File
import java.io.FileOutputStream

/**
 * Intercepts `/api/...` & local asset requests inside WebView so the React SPA runs
 * 100% offline against the local Kotlin ONNX OCR engine and Android SQLite DB.
 */
class OfflineApiBridge(
    private val context: Context,
    private val db: ReturDatabaseHelper,
    private val catalog: CatalogMatcher,
    private val ocrEngineLazy: Lazy<OnnxOcrEngine>,
    private val onExportExcelRequested: (File) -> Unit
) {
    private val uploadsDir = File(context.filesDir, "uploads").apply { mkdirs() }
    private val cropsDir = File(context.filesDir, "crops").apply { mkdirs() }
    private val exportsDir = File(context.filesDir, "exports").apply { mkdirs() }

    @Volatile
    private var liveCatalog: CatalogMatcher? = null

    private fun getLiveCatalog(): CatalogMatcher {
        val cached = liveCatalog
        if (cached != null) return cached
        val arr = db.getMasterCatalog()
        val built = if (arr.length() > 0) CatalogMatcher.fromJsonString(arr.toString()) else catalog
        liveCatalog = built
        return built
    }

    private fun invalidateCatalogCache() {
        liveCatalog = null
    }

    private fun jsonResp(obj: Any, status: Int = 200): WebResourceResponse {
        val bytes = obj.toString().toByteArray(Charsets.UTF_8)
        val headers = mapOf("Access-Control-Allow-Origin" to "*")
        return WebResourceResponse("application/json", "UTF-8", status, "OK", headers, ByteArrayInputStream(bytes))
    }

    private fun htmlResp(html: String, status: Int = 200): WebResourceResponse {
        val bytes = html.toByteArray(Charsets.UTF_8)
        return WebResourceResponse("text/html", "UTF-8", status, "OK", emptyMap(), ByteArrayInputStream(bytes))
    }

    fun handleRequest(req: WebResourceRequest, pendingBody: ByteArray?): WebResourceResponse? {
        val path = req.url.path ?: return null
        val method = req.method.uppercase()

        if (path == "/qualita-logo.png") {
            return WebResourceResponse(
                "image/png",
                null,
                context.assets.open("web/qualita-logo.png")
            )
        }

        if (path.startsWith("/assets/uploads/")) {
            val fname = path.removePrefix("/assets/uploads/")
            val f = File(uploadsDir, fname)
            if (f.isFile) {
                val mime = if (fname.endsWith(".png", ignoreCase = true)) "image/png" else "image/jpeg"
                return WebResourceResponse(mime, null, f.inputStream())
            }
        }

        // Serve offline row & Qty crop previews for Audit & Triage screen
        if (path.startsWith("/assets/crops/")) {
            val rel = path.removePrefix("/assets/crops/")
            val f = File(cropsDir, rel)
            if (f.isFile && f.canonicalPath.startsWith(cropsDir.canonicalPath)) {
                val mime = if (rel.endsWith(".png", ignoreCase = true)) "image/png" else "image/jpeg"
                return WebResourceResponse(mime, null, f.inputStream())
            }
        }

        if (!path.startsWith("/api/")) return null

        return try {
            when {
                path == "/api/health" -> jsonResp(JSONObject().put("status", "ok").put("offline", true))
                path == "/api/documents" && method == "GET" ->
                    jsonResp(JSONObject().put("documents", db.listDocuments()))
                path == "/api/verified-returs" && method == "GET" ->
                    jsonResp(
                        JSONObject()
                            .put("records", db.listVerifiedReturs())
                            .put("backend", JSONObject().put("engine", "ANDROID_SQLITE").put("label", "SQLite Offline C50H"))
                    )
                Regex("^/api/verified-returs/([^/]+)$").matches(path) && method == "DELETE" -> {
                    val docId = Regex("^/api/verified-returs/([^/]+)$").find(path)!!.groupValues[1]
                    db.deleteVerifiedRetur(docId)
                    jsonResp(JSONObject().put("status", "deleted").put("doc_id", docId))
                }
                Regex("^/api/verified-returs/([^/]+)/berita-acara$").matches(path) && method == "GET" -> {
                    val docId = Regex("^/api/verified-returs/([^/]+)/berita-acara$").find(path)!!.groupValues[1]
                    val doc = db.getVerifiedReturById(docId) ?: db.getDocumentById(docId)
                        ?: return htmlResp("<h3>Arsip dokumen tidak ditemukan</h3>", 404)
                    htmlResp(BeritaAcaraRenderer.renderHtml(doc))
                }
                Regex("^/api/verified-returs/([^/]+)/export/excel$").matches(path) && method == "GET" -> {
                    val docId = Regex("^/api/verified-returs/([^/]+)/export/excel$").find(path)!!.groupValues[1]
                    val doc = db.getVerifiedReturById(docId) ?: db.getDocumentById(docId)
                        ?: return jsonResp(JSONObject().put("detail", "Not found"), 404)
                    val outFile = File(exportsDir, "Berita_Acara_${docId}.xlsx")
                    SimpleXlsxExporter.exportXlsx(doc, outFile)
                    onExportExcelRequested(outFile)
                    WebResourceResponse(
                        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        null,
                        200,
                        "OK",
                        mapOf("Content-Disposition" to "attachment; filename=\"${outFile.name}\""),
                        outFile.inputStream()
                    )
                }
                path == "/api/self-learning/samples" && method == "GET" ->
                    jsonResp(
                        JSONObject()
                            .put("samples", db.listSelfLearningSamples(50))
                            .put("total", db.selfLearningCount())
                    )
                path == "/api/evaluate" && method == "GET" ->
                    jsonResp(
                        JSONObject()
                            .put("measured", false)
                            .put("status", "OFFLINE_APK")
                            .put("methods", JSONArray())
                    )
                path == "/api/self-learning/status" && method == "GET" ->
                    jsonResp(
                        JSONObject()
                            .put("total_samples", db.selfLearningCount())
                            .put("model_active", true)
                            .put("training", JSONObject().put("state", "idle"))
                    )
                path == "/api/upload" && method == "POST" -> handleUpload(req, pendingBody)
                Regex("^/api/documents/([^/]+)$").matches(path) && method == "GET" -> {
                    val docId = Regex("^/api/documents/([^/]+)$").find(path)!!.groupValues[1]
                    val doc = db.getDocumentById(docId) ?: return jsonResp(JSONObject().put("detail", "Not found"), 404)
                    jsonResp(doc)
                }
                Regex("^/api/documents/([^/]+)$").matches(path) && method == "DELETE" -> {
                    val docId = Regex("^/api/documents/([^/]+)$").find(path)!!.groupValues[1]
                    db.deleteDocument(docId)
                    File(cropsDir, docId).deleteRecursively()
                    jsonResp(JSONObject().put("status", "deleted"))
                }
                Regex("^/api/documents/([^/]+)/rows/(\\d+)/confirm$").matches(path) && method == "POST" -> {
                    val m = Regex("^/api/documents/([^/]+)/rows/(\\d+)/confirm$").find(path)!!
                    val docId = m.groupValues[1]
                    val rowId = m.groupValues[2].toInt()
                    val bodyJson = JSONObject(String(pendingBody ?: ByteArray(0), Charsets.UTF_8))
                    val confirmedQty = bodyJson.optInt("confirmed_qty", -1)
                    val note = bodyJson.optString("note", "Terkonfirmasi operator")
                    val updated = db.confirmRowQuick(docId, rowId, confirmedQty, note)
                        ?: return jsonResp(JSONObject().put("detail", "Not found"), 404)
                    jsonResp(
                        JSONObject()
                            .put("status", "confirmed")
                            .put("document", updated)
                            .put("collected_sample", confirmedQty > 0)
                    )
                }
                path == "/api/catalog" && method == "GET" ->
                    jsonResp(JSONObject().put("catalog", db.getMasterCatalog()))
                path == "/api/catalog" && method == "POST" -> {
                    val bodyJson = JSONObject(String(pendingBody ?: ByteArray(0), Charsets.UTF_8))
                    val item = db.addCatalogItem(
                        plu = bodyJson.optString("plu", ""),
                        name = bodyJson.optString("name", ""),
                        unit = bodyJson.optString("unit", "BAG"),
                        standardConv = bodyJson.optString("standard_conv", "1 * 1")
                    )
                    invalidateCatalogCache()
                    jsonResp(JSONObject().put("status", "created").put("item", item).put("catalog", db.getMasterCatalog()))
                }
                Regex("^/api/catalog/([^/]+)$").matches(path) && method == "DELETE" -> {
                    val plu = Regex("^/api/catalog/([^/]+)$").find(path)!!.groupValues[1]
                    db.deleteCatalogItem(plu)
                    invalidateCatalogCache()
                    jsonResp(JSONObject().put("status", "deleted").put("plu", plu).put("catalog", db.getMasterCatalog()))
                }
                Regex("^/api/documents/([^/]+)/rows$").matches(path) && method == "POST" -> {
                    val docId = Regex("^/api/documents/([^/]+)/rows$").find(path)!!.groupValues[1]
                    val bodyJson = JSONObject(String(pendingBody ?: ByteArray(0), Charsets.UTF_8))
                    val res = db.addDocumentRow(docId, bodyJson)
                        ?: return jsonResp(JSONObject().put("detail", "Not found"), 404)
                    jsonResp(
                        JSONObject()
                            .put("status", "created")
                            .put("row_id", res.getInt("row_id"))
                            .put("document", res.getJSONObject("document"))
                    )
                }
                Regex("^/api/documents/([^/]+)/rows/(\\d+)$").matches(path) && method == "PUT" -> {
                    val m = Regex("^/api/documents/([^/]+)/rows/(\\d+)$").find(path)!!
                    val bodyJson = JSONObject(String(pendingBody ?: ByteArray(0), Charsets.UTF_8))
                    val updated = db.updateRowFullAudit(m.groupValues[1], m.groupValues[2].toInt(), bodyJson)
                        ?: return jsonResp(JSONObject().put("detail", "Not found"), 404)
                    jsonResp(JSONObject().put("status", "updated").put("document", updated))
                }
                Regex("^/api/documents/([^/]+)/berita-acara$").matches(path) && method == "PUT" -> {
                    val docId = Regex("^/api/documents/([^/]+)/berita-acara$").find(path)!!.groupValues[1]
                    val bodyJson = JSONObject(String(pendingBody ?: ByteArray(0), Charsets.UTF_8))
                    val updated = db.updateBeritaAcara(docId, bodyJson)
                        ?: return jsonResp(JSONObject().put("detail", "Not found"), 404)
                    jsonResp(JSONObject().put("status", "updated").put("document", updated))
                }
                Regex("^/api/documents/([^/]+)/berita-acara$").matches(path) && method == "GET" -> {
                    val docId = Regex("^/api/documents/([^/]+)/berita-acara$").find(path)!!.groupValues[1]
                    val doc = db.getDocumentById(docId) ?: return htmlResp("<h3>Dokumen tidak ditemukan</h3>", 404)
                    htmlResp(BeritaAcaraRenderer.renderHtml(doc))
                }
                Regex("^/api/documents/([^/]+)/export/excel$").matches(path) && method == "GET" -> {
                    val docId = Regex("^/api/documents/([^/]+)/export/excel$").find(path)!!.groupValues[1]
                    val doc = db.getDocumentById(docId) ?: return jsonResp(JSONObject().put("detail", "Not found"), 404)
                    val outFile = File(exportsDir, "Berita_Acara_${docId}.xlsx")
                    SimpleXlsxExporter.exportXlsx(doc, outFile)
                    onExportExcelRequested(outFile)
                    WebResourceResponse(
                        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        null,
                        200,
                        "OK",
                        mapOf("Content-Disposition" to "attachment; filename=\"${outFile.name}\""),
                        outFile.inputStream()
                    )
                }
                Regex("^/api/documents/([^/]+)/finalize$").matches(path) && method == "POST" -> {
                    val docId = Regex("^/api/documents/([^/]+)/finalize$").find(path)!!.groupValues[1]
                    val res = db.finalizeDocument(docId, "Operator C50H", "VERIFIED")
                        ?: return jsonResp(JSONObject().put("detail", "Not found"), 404)
                    jsonResp(res)
                }
                Regex("^/api/comparison/([^/]+)$").matches(path) && method == "GET" -> {
                    val docId = Regex("^/api/comparison/([^/]+)$").find(path)!!.groupValues[1]
                    val doc = db.getDocumentById(docId)
                    jsonResp(
                        JSONObject()
                            .put("doc_id", docId)
                            .put("total_form4t_qty", doc?.optInt("total_qty", 0) ?: 0)
                            .put("total_cv_qty", 0)
                            .put("items", JSONArray())
                    )
                }
                else -> jsonResp(JSONObject().put("status", "ok"))
            }
        } catch (e: Exception) {
            jsonResp(JSONObject().put("detail", e.message ?: "Offline error"), 500)
        }
    }

    private fun handleUpload(req: WebResourceRequest, bodyBytes: ByteArray?): WebResourceResponse {
        if (bodyBytes == null || bodyBytes.isEmpty()) {
            return jsonResp(JSONObject().put("detail", "File gambar kosong"), 400)
        }
        val contentType = req.requestHeaders["Content-Type"] ?: req.requestHeaders["content-type"] ?: ""
        val imageBytes = extractMultipartFileBytes(bodyBytes, contentType) ?: bodyBytes
        val rawBitmap = BitmapFactory.decodeByteArray(imageBytes, 0, imageBytes.size)
            ?: return jsonResp(JSONObject().put("detail", "Format gambar tidak didukung"), 400)

        val docId = "scan_${System.currentTimeMillis()}"
        val docCropsDir = File(cropsDir, docId).apply { mkdirs() }
        val scaledFull = ImagePreprocessor.limitMaxDimension(rawBitmap, 1600)
        if (scaledFull !== rawBitmap) rawBitmap.recycle()

        val engine = ocrEngineLazy.value
        val activeCat = getLiveCatalog()

        // Helper: find best upright orientation using Stage-1 only (ocrEngine = null, cropsDir = null -> 30-40% faster!)
        fun searchBestOrientation(baseBmp: Bitmap): Triple<Bitmap, List<OcrBox>, Pair<Int, Float>> {
            var bAngle = 0f
            var bBmp = baseBmp
            var bBoxes = engine.detectAndRecognize(baseBmp)
            var bRows = Form4tParser.parseDocument(docId, "c50h_scan.jpg", baseBmp, bBoxes, null, activeCat, null).optInt("total_rows", 0)
            if (bRows < 3 || bBoxes.size < 10) {
                for (rot in listOf(90f, 270f, 180f)) {
                    val cBmp = ImagePreprocessor.rotateBitmap(baseBmp, rot)
                    val cBoxes = engine.detectAndRecognize(cBmp)
                    val cRows = Form4tParser.parseDocument(docId, "c50h_scan.jpg", cBmp, cBoxes, null, activeCat, null).optInt("total_rows", 0)
                    if (cRows > bRows || (cRows == bRows && cBoxes.size > bBoxes.size)) {
                        if (bBmp !== baseBmp) bBmp.recycle()
                        bBmp = cBmp
                        bBoxes = cBoxes
                        bRows = cRows
                        bAngle = rot
                    } else if (cBmp !== baseBmp) {
                        cBmp.recycle()
                    }
                    if (bRows >= 8) break
                }
            }
            return Triple(bBmp, bBoxes, bRows to bAngle)
        }

        // Optional union ROI crop from UI 2-box scanner, with automatic fallback to full image if ROI misses paper
        val roiHeader = req.requestHeaders["X-Offline-Scan-Rois"] ?: req.requestHeaders["x-offline-scan-rois"]
        val roiBmp = applyOptionalScanRoi(scaledFull, roiHeader)
        var scaled = roiBmp ?: scaledFull

        var (bestBmp, bestBoxes, rowsAndAngle) = searchBestOrientation(scaled)
        var bestRowCount = rowsAndAngle.first
        var bestAngle = rowsAndAngle.second

        if (roiBmp != null && bestRowCount < 2) {
            // ROI missed the paper -> safely fall back to full uncropped image
            if (bestBmp !== scaled) bestBmp.recycle()
            roiBmp.recycle()
            scaled = scaledFull
            val fb = searchBestOrientation(scaledFull)
            bestBmp = fb.first
            bestBoxes = fb.second
            bestRowCount = fb.third.first
            bestAngle = fb.third.second
        } else if (roiBmp != null) {
            scaledFull.recycle()
        }

        val fineSkew = ImagePreprocessor.estimateSkewAngle(bestBmp)
        var winningBoxes = bestBoxes
        val upright = if (kotlin.math.abs(fineSkew) >= 1.2f) {
            val deskewed = ImagePreprocessor.rotateBitmap(bestBmp, -fineSkew)
            val reBoxes = engine.detectAndRecognize(deskewed)
            val reRows = Form4tParser.parseDocument(docId, "c50h_scan.jpg", deskewed, reBoxes, null, activeCat, null).optInt("total_rows", 0)
            if (reRows >= bestRowCount) {
                bestRowCount = reRows
                winningBoxes = reBoxes
                bestAngle += fineSkew
                deskewed
            } else {
                deskewed.recycle()
                bestBmp
            }
        } else {
            bestBmp
        }

        val bw = ImagePreprocessor.camScannerBw(upright)
        var finalCropBmp = upright
        // Always evaluate enhanced camScannerBw pass (Stage-1 only) and pick higher-quality result
        val bwBoxes = engine.detectAndRecognize(bw)
        val bwRows = Form4tParser.parseDocument(docId, "c50h_scan.jpg", bw, bwBoxes, null, activeCat, null).optInt("total_rows", 0)
        val baseConfSum = winningBoxes.sumOf { it.conf.toDouble() }
        val bwConfSum = bwBoxes.sumOf { it.conf.toDouble() }
        if (bwRows > bestRowCount || (bwRows >= bestRowCount && bwRows > 0 && bwConfSum > baseConfSum * 1.03)) {
            winningBoxes = bwBoxes
            finalCropBmp = bw
        }

        // Single final parse WITH Stage-2 ONNX (SVTR-Adapter + Vision-CRNN) & crop archival
        val docJson = Form4tParser.parseDocument(docId, "c50h_scan.jpg", finalCropBmp, winningBoxes, engine, activeCat, docCropsDir)

        val outImgFile = File(uploadsDir, "${docId}_bw.jpg")
        FileOutputStream(outImgFile).use { fos ->
            bw.compress(Bitmap.CompressFormat.JPEG, 92, fos)
        }

        docJson.put("image_path", "assets/uploads/${outImgFile.name}")
        docJson.put("image_url", "assets/uploads/${outImgFile.name}")
        docJson.put("deskew_angle", bestAngle.toDouble())
        db.saveDocument(docJson)

        if (bw !== upright) bw.recycle()
        if (upright !== bestBmp) upright.recycle()
        if (bestBmp !== scaled) bestBmp.recycle()
        scaled.recycle()
        return jsonResp(docJson)
    }

    private fun applyOptionalScanRoi(src: Bitmap, roiJsonStr: String?): Bitmap? {
        if (roiJsonStr.isNullOrBlank()) return null
        return try {
            val root = JSONObject(roiJsonStr)
            var minX = 1.0
            var minY = 1.0
            var maxX = 0.0
            var maxY = 0.0
            var found = 0
            for (k in listOf("name_box", "qty_box")) {
                val b = root.optJSONObject(k) ?: continue
                val x1 = b.optDouble("xmin", -1.0)
                val y1 = b.optDouble("ymin", -1.0)
                val x2 = b.optDouble("xmax", -1.0)
                val y2 = b.optDouble("ymax", -1.0)
                if (x1 in 0.0..1.0 && y1 in 0.0..1.0 && x2 > x1 && y2 > y1) {
                    if (x1 < minX) minX = x1
                    if (y1 < minY) minY = y1
                    if (x2 > maxX) maxX = x2
                    if (y2 > maxY) maxY = y2
                    found++
                }
            }
            if (found == 0 || (maxX - minX) < 0.25 || (maxY - minY) < 0.20) return null
            // Gentle safety padding so edge digits/headers are never clipped
            val px1 = ((minX - 0.03).coerceAtLeast(0.0) * src.width).toInt()
            val py1 = ((minY - 0.05).coerceAtLeast(0.0) * src.height).toInt()
            val px2 = ((maxX + 0.03).coerceAtMost(1.0) * src.width).toInt()
            val py2 = ((maxY + 0.05).coerceAtMost(1.0) * src.height).toInt()
            if (px2 - px1 < 200 || py2 - py1 < 200) return null
            ImagePreprocessor.cropSafe(src, py1, px1, py2, px2)
        } catch (_: Exception) {
            null
        }
    }

    private fun extractMultipartFileBytes(raw: ByteArray, contentType: String): ByteArray? {
        val boundaryMatch = Regex("boundary=([^;\\s]+)").find(contentType) ?: return null
        val boundary = "--" + boundaryMatch.groupValues[1].trim('"')
        val bBytes = boundary.toByteArray(Charsets.ISO_8859_1)

        var pos = indexOfBytes(raw, bBytes, 0)
        while (pos >= 0) {
            val partStart = pos + bBytes.size + 2
            if (partStart >= raw.size) break
            val nextPos = indexOfBytes(raw, bBytes, partStart)
            if (nextPos < 0) break
            val headerEnd = indexOfBytes(raw, "\r\n\r\n".toByteArray(Charsets.ISO_8859_1), partStart)
            if (headerEnd in partStart until nextPos) {
                val hdrStr = String(raw, partStart, headerEnd - partStart, Charsets.UTF_8)
                if (hdrStr.contains("name=\"file\"") || hdrStr.contains("filename=")) {
                    val dataStart = headerEnd + 4
                    val dataEnd = maxOf(dataStart, nextPos - 2)
                    return raw.copyOfRange(dataStart, dataEnd)
                }
            }
            pos = nextPos
        }
        return null
    }

    private fun indexOfBytes(haystack: ByteArray, needle: ByteArray, fromIdx: Int): Int {
        if (needle.isEmpty() || haystack.size < needle.size) return -1
        outer@ for (i in fromIdx..(haystack.size - needle.size)) {
            for (j in needle.indices) {
                if (haystack[i + j] != needle[j]) continue@outer
            }
            return i
        }
        return -1
    }
}
