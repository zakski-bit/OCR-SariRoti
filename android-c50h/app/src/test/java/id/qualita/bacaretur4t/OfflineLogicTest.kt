package id.qualita.bacaretur4t

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.util.zip.ZipFile

class OfflineLogicTest {

    @Test
    fun catalogMatcherResolvesPluSuffixAndFuzzyName() {
        val matcher = CatalogMatcher(
            listOf(
                CatalogItem("183352", "SARI ROTI SW COKLAT 49G", "BAG"),
                CatalogItem("046782", "SARI ROTI TAWAR SPECIAL", "BAG"),
                CatalogItem("117102", "SARI ROTI KASUR KEJU 180G", "BAG")
            )
        )
        val bySuffix = matcher.match("83352", "SARI ROTI")
        assertEquals("183352", bySuffix.item?.plu)
        assertTrue(bySuffix.matchedByPlu)

        val byFuzzy = matcher.match("", "SARIROTI KASUR KEJU 180G")
        assertEquals("117102", byFuzzy.item?.plu)
    }

    @Test
    fun form4tParserExtractsRowsMetadataAndExports() {
        val catalog = CatalogMatcher(
            listOf(CatalogItem("183352", "SARI ROTI SW COKLAT 49G", "BAG"))
        )
        val boxes = listOf(
            OcrBox(40f, 450f, 62f, 560f, "NOMOR TPP", 0.96f),
            OcrBox(40f, 570f, 62f, 750f, ": TPP-2026-088", 0.95f),
            OcrBox(70f, 450f, 92f, 560f, "TGL RETUR", 0.95f),
            OcrBox(70f, 570f, 92f, 610f, "!", 0.90f),
            OcrBox(100f, 450f, 122f, 560f, "Jam Cetak", 0.95f),
            OcrBox(100f, 570f, 122f, 700f, ": 11:11:50", 0.97f),
            OcrBox(240f, 40f, 265f, 150f, "NAMA BARANG", 0.99f),
            OcrBox(240f, 520f, 265f, 570f, "QTY", 0.99f),
            OcrBox(290f, 40f, 315f, 360f, "183352 SARI ROTI SW COKLAT 49G", 0.98f),
            OcrBox(290f, 525f, 315f, 565f, "162", 0.98f),
            OcrBox(1120f, 50f, 1145f, 380f, "Cikarang, Jumat 27 November 2026", 0.94f)
        )

        val doc = Form4tParser.parseDocument("doc_test", "scan.jpg", null, boxes, null, catalog)
        assertEquals(1, doc.getInt("total_rows"))
        assertEquals(162, doc.getInt("total_qty"))
        val ba = doc.getJSONObject("berita_acara")
        assertEquals("TPP-2026-088", ba.getString("nomor_tpp"))
        assertEquals("", ba.getString("tgl_retur"))
        assertEquals("11:11:50", ba.getString("jam_cetak"))
        assertEquals("Cikarang", ba.getString("tempat"))
        assertEquals("Jumat", ba.getString("hari"))

        val html = BeritaAcaraRenderer.renderHtml(doc)
        assertTrue(html.contains("TPP-2026-088"))
        assertTrue(html.contains("162 pcs"))
        assertTrue(html.contains("Cikarang, Jumat 27 November 2026"))

        val tmpXlsx = File.createTempFile("ba_test", ".xlsx")
        try {
            SimpleXlsxExporter.exportXlsx(doc, tmpXlsx)
            assertTrue(tmpXlsx.exists() && tmpXlsx.length() > 500)
            ZipFile(tmpXlsx).use { zf ->
                assertTrue(zf.getEntry("xl/worksheets/sheet1.xml") != null)
            }
        } finally {
            tmpXlsx.delete()
        }
    }

    @Test
    fun ppocrKeysAndCtcDecoderHaveNoOffByOneShift() {
        val keysFile = File("src/main/assets/models/ppocr_keys.txt")
        assertTrue("Missing ppocr_keys.txt", keysFile.isFile)
        val keys = keysFile.readLines(Charsets.UTF_8)
        assertEquals("blank", keys[0])
        assertEquals("S", keys[1217])
        assertEquals("A", keys[1221])
        assertEquals("R", keys[5127])
        assertEquals("I", keys[3587])

        // Simulated CTC steps with duplicates and blanks for "SARI"
        val steps = listOf(1217, 1217, 0, 1221, 5127, 3587)
        val logits = Array(steps.size) { t ->
            FloatArray(keys.size) { idx -> if (idx == steps[t]) 0.99f else 0.0f }
        }
        val (decoded, conf) = OnnxOcrEngine.decodeLineCtc(logits, keys)
        assertEquals("SARI", decoded)
        assertTrue(conf > 0.95f)
    }

    @Test
    fun digitCtcAppliesSoftmaxToRawLogitsAndComputesMargin() {
        // Raw logits outside [0..1] for ambiguous "65" vs "66"
        val t0 = FloatArray(11) { -4.0f }.apply { this[7] = 5.0f }          // '6' high conf
        val t1 = FloatArray(11) { -4.0f }.apply { this[0] = 5.0f }          // blank
        val t2 = FloatArray(11) { -4.0f }.apply { this[6] = 2.1f; this[7] = 1.9f } // '5' vs '6' close call
        val pred = OnnxOcrEngine.decodeDigitCtc(arrayOf(t0, t1, t2))
        assertEquals("65", pred.text)
        assertTrue("Conf must be calibrated [0..1], got ${pred.conf}", pred.conf in 0.5f..0.95f)
        assertTrue("Margin must reflect close call (< 0.15), got ${pred.margin}", pred.margin < 0.15f)
    }

    @Test
    fun form4tParserHandlesLeftClippedProductNames() {
        val catalog = CatalogMatcher(
            listOf(
                CatalogItem("183352", "SARI ROTI SW COKLAT 49G", "BAG"),
                CatalogItem("500492", "SARI ROTI TAWAR DOUBLE SOFT360G", "PCS")
            )
        )
        val boxes = listOf(
            OcrBox(240f, 520f, 265f, 570f, "QTY", 0.99f),
            OcrBox(290f, 15f, 315f, 260f, "TI SW COKLAT 49G ; BAG", 0.94f),
            OcrBox(290f, 525f, 315f, 565f, "897", 0.96f),
            OcrBox(325f, 15f, 350f, 270f, "R DOUBLE SOFT360G ; PCS", 0.93f),
            OcrBox(325f, 525f, 350f, 565f, "4", 0.97f)
        )
        val doc = Form4tParser.parseDocument("doc_clip", "clip.jpg", null, boxes, null, catalog)
        assertEquals(2, doc.getInt("total_rows"))
        assertEquals(901, doc.getInt("total_qty"))
    }

    @Test
    fun form4tParserExcludesHeadersStrips3DigitPluAndNeverUsesKonversiAsQty() {
        val catalog = CatalogMatcher(
            listOf(
                CatalogItem("000672", "SARI ROTI SW KRIM KEJU 49G", "BAG"),
                CatalogItem("183352", "SARI ROTI SW COKLAT 49G", "BAG")
            )
        )
        val boxes = listOf(
            // Header line with dot-matrix typos
            OcrBox(200f, 30f, 224f, 180f, "NAMA BARAN6", 0.92f),
            OcrBox(200f, 280f, 224f, 360f, "NO EATCH", 0.90f),
            OcrBox(200f, 520f, 224f, 565f, "QTY", 0.99f),
            OcrBox(200f, 600f, 224f, 690f, "KONVERSI", 0.98f),
            // Row 1: 3-digit clipped PLU + Qty=295 + Konversi '1' and '1'
            OcrBox(260f, 25f, 284f, 330f, "672 SARI ROTI SW KRIM KEJU 49G ; BAG", 0.95f),
            OcrBox(260f, 522f, 284f, 562f, "295", 0.97f),
            OcrBox(260f, 605f, 284f, 620f, "1", 0.98f),
            OcrBox(260f, 650f, 284f, 665f, "1", 0.98f),
            // Row 2: Qty missing on Stage-1, ONLY Konversi '1' present -> Qty MUST stay null, NEVER 1!
            OcrBox(295f, 25f, 319f, 330f, "183352 SARI ROTI SW COKLAT 49G ; BAG", 0.95f),
            OcrBox(295f, 605f, 319f, 620f, "1", 0.98f),
            OcrBox(295f, 650f, 319f, 665f, "1", 0.98f)
        )
        val doc = Form4tParser.parseDocument("doc_parity", "parity.jpg", null, boxes, null, catalog)
        assertEquals("Header typos must NEVER become product rows", 2, doc.getInt("total_rows"))
        val rows = doc.getJSONArray("rows")
        val r0 = rows.getJSONObject(0)
        assertEquals("000672", r0.getString("plu"))
        assertTrue("PLU must not leak into name", !r0.getString("name").startsWith("672"))
        assertEquals(295, r0.getInt("qty"))
        assertEquals("1 * 1", r0.getString("conv"))

        val r1 = rows.getJSONObject(1)
        assertTrue("Konversi '1' must NEVER be used as Qty when Qty is missing", r1.isNull("qty"))
        assertEquals("1 * 1", r1.getString("conv"))
    }

    @Test
    fun parserQuarantinesNoisyQtyPluMismatchAndExtractsBatchUnit() {
        val catalog = CatalogMatcher(
            listOf(
                CatalogItem("007002", "SARI ROTI ZPR CREAMY CKT 55G", "BAG"),
                CatalogItem("000702", "SARI ROTI ZPR CREAMY KEJU 55G", "BAG")
            )
        )
        // Row 1: misread 1-digit PLU (000702 instead of 007002) on clearly printed CREAMY CKT, noisy Qty 'B2', Batch 'PRG 27/SEP/2026'
        val boxes = listOf(
            OcrBox(260f, 20f, 284f, 340f, "000702 SARI ROTI ZPR CREAMY CKT 55G ; PCS", 0.96f),
            OcrBox(260f, 520f, 284f, 558f, "B2", 0.91f),
            OcrBox(260f, 610f, 284f, 640f, "1*1", 0.95f),
            OcrBox(260f, 700f, 284f, 840f, "PRG 27/SEP/2026", 0.95f)
        )
        val doc = Form4tParser.parseDocument("doc_edge", "edge.jpg", null, boxes, null, catalog)
        assertEquals(1, doc.getInt("total_rows"))
        val r0 = doc.getJSONArray("rows").getJSONObject(0)
        assertEquals("SARI ROTI ZPR CREAMY CKT 55G", r0.getString("name"))
        assertEquals("PCS", r0.getString("unit"))
        assertEquals("PRG 27/SEP/2026", r0.getString("batch"))
        assertTrue("Noisy Qty 'B2' must NEVER silently auto-confirm as 2", r0.isNull("qty"))
        assertEquals("QUARANTINE_REVIEW", r0.getString("status"))
    }

    @Test
    fun catalogMatcherResolvesSpacelessGluedDotMatrixNamesFromRealC50hScans() {
        val seedFile = File("src/main/assets/catalog_seed.json")
        assertTrue("Missing catalog_seed.json", seedFile.isFile)
        val matcher = CatalogMatcher.fromJsonString(seedFile.readText(Charsets.UTF_8))

        val cases = listOf(
            "SARIROTIGOKLAT69GBAG" to "016832",
            "SARIROTISOSEKCCKLATKEJL214G" to "946962",
            "SARIROTIZPRCREAMYKEJUG5G" to "000702",
            "SARIROTIKASLRNRIMMESSESTBSS" to "174992",
            "SARIROMSW2DPERCRMCHOCO4SG:EA" to "104762",
            "SARIROTISWCHOCOBLAST45G" to "001592",
            "GARIROTITAWARKLASIK3SOG" to "006112",
            "SARIKUEWAFFLEORI3SG" to "085152",
            "SARIKUEDORAYANMARTABAKS3GBAG" to "001483",
            "SARIROTISWSRIKAYA.MEOAN49G" to "100102"
        )
        for ((ocrRaw, expectedPlu) in cases) {
            val res = matcher.match("", ocrRaw)
            assertEquals("Failed to match '$ocrRaw'", expectedPlu, res.item?.plu)
        }
    }

    @Test
    fun form4tParserPreservesHandwrittenAddendumBelowPrintedTable() {
        val catalog = CatalogMatcher(
            listOf(CatalogItem("183352", "SARI ROTI SW COKLAT 49G", "BAG"))
        )
        val boxes = listOf(
            OcrBox(100f, 40f, 120f, 150f, "NAMA BARANG", 0.99f),
            OcrBox(100f, 520f, 120f, 570f, "QTY", 0.99f),
            OcrBox(150f, 40f, 175f, 340f, "183352 SARI ROTI SW COKLAT 49G", 0.98f),
            OcrBox(150f, 525f, 175f, 565f, "20", 0.98f),
            // Handwritten addendum below last printed row (does NOT match SARI ROTI)
            OcrBox(205f, 45f, 230f, 260f, "PANDAN MANIS BARU", 0.72f),
            OcrBox(205f, 525f, 230f, 565f, "12", 0.75f),
            // Signature block below addendum
            OcrBox(310f, 60f, 335f, 180f, "DITERIMA", 0.95f),
            OcrBox(310f, 420f, 335f, 540f, "DISETUJUI", 0.95f)
        )
        val doc = Form4tParser.parseDocument("doc_add", "scan.jpg", null, boxes, null, catalog)
        assertEquals(2, doc.getInt("total_rows"))
        assertEquals(32, doc.getInt("total_qty"))
        val row2 = doc.getJSONArray("rows").getJSONObject(1)
        assertEquals("QUARANTINE_REVIEW", row2.getString("status"))
        assertTrue(row2.getBoolean("htr_used"))
        assertEquals(12, row2.getInt("qty"))
    }
}
