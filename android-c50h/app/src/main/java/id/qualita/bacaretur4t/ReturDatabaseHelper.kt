package id.qualita.bacaretur4t

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper
import org.json.JSONArray
import org.json.JSONObject

class ReturDatabaseHelper(context: Context) : SQLiteOpenHelper(context, "retur_c50h_offline.db", null, 3) {

    private val appContext = context.applicationContext

    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                filename TEXT NOT NULL,
                image_path TEXT NOT NULL,
                signature TEXT DEFAULT '',
                total_rows INTEGER DEFAULT 0,
                total_qty INTEGER DEFAULT 0,
                quarantined_count INTEGER DEFAULT 0,
                declared_total INTEGER DEFAULT NULL,
                berita_acara_json TEXT DEFAULT '',
                ground_truth_json TEXT DEFAULT '',
                created_at INTEGER NOT NULL
            )
            """.trimIndent()
        )
        db.execSQL(
            """
            CREATE TABLE IF NOT EXISTS document_rows (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id TEXT NOT NULL,
                row_id INTEGER NOT NULL,
                plu TEXT NOT NULL,
                name TEXT NOT NULL,
                model_name TEXT DEFAULT '-',
                unit TEXT NOT NULL,
                qty INTEGER NOT NULL,
                conv TEXT DEFAULT '-',
                batch TEXT DEFAULT '-',
                exp_date TEXT DEFAULT '-',
                keterangan TEXT DEFAULT '-',
                conf TEXT DEFAULT '99.0%',
                status TEXT DEFAULT 'CONFIRMED',
                candidates_json TEXT DEFAULT '[]',
                confs_json TEXT DEFAULT '[]',
                note TEXT DEFAULT '',
                qty_crop_url TEXT DEFAULT '',
                row_crop_url TEXT DEFAULT ''
            )
            """.trimIndent()
        )
        db.execSQL(
            """
            CREATE TABLE IF NOT EXISTS verified_returs (
                doc_id TEXT PRIMARY KEY,
                doc_name TEXT NOT NULL,
                operator_name TEXT DEFAULT 'Operator QC',
                signature TEXT DEFAULT '-',
                total_rows INTEGER DEFAULT 0,
                total_qty INTEGER DEFAULT 0,
                audit_status TEXT DEFAULT 'VERIFIED',
                rows_json TEXT DEFAULT '[]',
                berita_acara_json TEXT DEFAULT '',
                verified_at INTEGER NOT NULL
            )
            """.trimIndent()
        )
        db.execSQL(
            """
            CREATE TABLE IF NOT EXISTS self_learning_samples (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id TEXT NOT NULL,
                row_id INTEGER NOT NULL,
                qty_value INTEGER NOT NULL,
                sample_image_path TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                UNIQUE(doc_id, row_id)
            )
            """.trimIndent()
        )
        db.execSQL(
            """
            CREATE TABLE IF NOT EXISTS master_catalog (
                plu TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                unit TEXT NOT NULL,
                standard_conv TEXT DEFAULT '1 * 1'
            )
            """.trimIndent()
        )
        db.execSQL(
            """
            CREATE TABLE IF NOT EXISTS conveyor_cv_runs (
                doc_id TEXT PRIMARY KEY,
                source_name TEXT DEFAULT 'Conveyor Vision',
                items_json TEXT DEFAULT '[]',
                total_qty INTEGER DEFAULT 0,
                updated_at TEXT DEFAULT ''
            )
            """.trimIndent()
        )
        db.execSQL(
            """
            CREATE TABLE IF NOT EXISTS app_settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """.trimIndent()
        )
        seedCatalogIfEmpty(db)
    }

    private fun seedCatalogIfEmpty(db: SQLiteDatabase) {
        val cnt = db.rawQuery("SELECT COUNT(*) FROM master_catalog", null).use {
            if (it.moveToFirst()) it.getInt(0) else 0
        }
        if (cnt > 0) return
        try {
            val seedText = appContext.assets.open("catalog_seed.json").bufferedReader().readText()
            val arr = JSONArray(seedText)
            db.beginTransaction()
            try {
                for (i in 0 until arr.length()) {
                    val o = arr.getJSONObject(i)
                    val cv = ContentValues().apply {
                        put("plu", o.optString("plu", "").trim())
                        put("name", o.optString("name", "").trim().uppercase())
                        put("unit", o.optString("unit", "BAG").trim().uppercase())
                        put("standard_conv", o.optString("standard_conv", "1 * 1").trim())
                    }
                    db.insertWithOnConflict("master_catalog", null, cv, SQLiteDatabase.CONFLICT_REPLACE)
                }
                db.setTransactionSuccessful()
            } finally {
                db.endTransaction()
            }
        } catch (_: Exception) {
            // Non-fatal if asset missing in unit tests
        }
    }

    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) {
        if (oldVersion < 3) {
            try {
                db.execSQL("ALTER TABLE documents ADD COLUMN ground_truth_json TEXT DEFAULT ''")
            } catch (_: Exception) { /* column already exists */ }
            db.execSQL(
                """
                CREATE TABLE IF NOT EXISTS conveyor_cv_runs (
                    doc_id TEXT PRIMARY KEY,
                    source_name TEXT DEFAULT 'Conveyor Vision',
                    items_json TEXT DEFAULT '[]',
                    total_qty INTEGER DEFAULT 0,
                    updated_at TEXT DEFAULT ''
                )
                """.trimIndent()
            )
            db.execSQL(
                """
                CREATE TABLE IF NOT EXISTS app_settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """.trimIndent()
            )
        }
    }

    fun saveDocument(doc: JSONObject) {
        val db = writableDatabase
        val docId = doc.getString("id")
        val rows = doc.optJSONArray("rows") ?: JSONArray()
        val baNorm = BeritaAcaraSchema.normalize(doc.optJSONObject("berita_acara"))

        var totalQty = 0
        var quarCount = 0
        for (i in 0 until rows.length()) {
            val r = rows.getJSONObject(i)
            val qtyVal = if (r.isNull("qty")) -1 else r.optInt("qty", -1)
            if (qtyVal >= 0) totalQty += qtyVal
            val st = r.optString("status", "CONFIRMED")
            if (st.contains("QUARANTINE") || qtyVal < 0) quarCount++
        }

        db.beginTransaction()
        try {
            val docVals = ContentValues().apply {
                put("id", docId)
                put("name", doc.optString("name", docId))
                put("filename", doc.optString("filename", "scan.jpg"))
                put("image_path", doc.optString("image_path", ""))
                put("signature", doc.optString("signature", ""))
                put("total_rows", rows.length())
                put("total_qty", totalQty)
                put("quarantined_count", quarCount)
                if (doc.has("declared_total") && !doc.isNull("declared_total")) {
                    put("declared_total", doc.optInt("declared_total"))
                } else {
                    putNull("declared_total")
                }
                put("berita_acara_json", baNorm.toString())
                put("created_at", System.currentTimeMillis())
            }
            db.insertWithOnConflict("documents", null, docVals, SQLiteDatabase.CONFLICT_REPLACE)

            db.delete("document_rows", "doc_id = ?", arrayOf(docId))
            for (i in 0 until rows.length()) {
                val r = rows.getJSONObject(i)
                val qtyDb = if (r.isNull("qty")) -1 else r.optInt("qty", -1)
                val rv = ContentValues().apply {
                    put("doc_id", docId)
                    put("row_id", r.optInt("id", i + 1))
                    put("plu", r.optString("plu", "-"))
                    put("name", r.optString("name", "-"))
                    put("model_name", r.optString("model_name", "-"))
                    put("unit", r.optString("unit", "-"))
                    put("qty", qtyDb)
                    put("conv", r.optString("conv", "-"))
                    put("batch", r.optString("batch", "-"))
                    put("exp_date", r.optString("exp_date", "-"))
                    put("keterangan", r.optString("keterangan", "-"))
                    put("conf", r.optString("conf", "99.0%"))
                    put("status", r.optString("status", "CONFIRMED"))
                    put("candidates_json", (r.optJSONArray("candidates") ?: JSONArray()).toString())
                    put("confs_json", (r.optJSONArray("confs") ?: JSONArray()).toString())
                    put("note", r.optString("note", ""))
                    put("qty_crop_url", r.optString("qty_crop_url", ""))
                    put("row_crop_url", r.optString("row_crop_url", ""))
                }
                db.insert("document_rows", null, rv)
            }
            db.setTransactionSuccessful()
        } finally {
            db.endTransaction()
        }
    }

    fun getDocumentById(docId: String): JSONObject? {
        val db = readableDatabase
        val cur = db.rawQuery("SELECT * FROM documents WHERE id = ?", arrayOf(docId))
        val docObj = cur.use {
            if (!it.moveToFirst()) return null
            val baRaw = it.getString(it.getColumnIndexOrThrow("berita_acara_json"))
            val baParsed = try {
                if (baRaw.isNotBlank()) JSONObject(baRaw) else null
            } catch (_: Exception) {
                null
            }
            JSONObject().apply {
                put("id", it.getString(it.getColumnIndexOrThrow("id")))
                put("doc_id", it.getString(it.getColumnIndexOrThrow("id")))
                put("name", it.getString(it.getColumnIndexOrThrow("name")))
                put("filename", it.getString(it.getColumnIndexOrThrow("filename")))
                val imgPath = it.getString(it.getColumnIndexOrThrow("image_path"))
                put("image_path", imgPath)
                put("image_url", imgPath)
                put("signature", it.getString(it.getColumnIndexOrThrow("signature")))
                put("total_rows", it.getInt(it.getColumnIndexOrThrow("total_rows")))
                put("total_qty", it.getInt(it.getColumnIndexOrThrow("total_qty")))
                put("quarantined_count", it.getInt(it.getColumnIndexOrThrow("quarantined_count")))
                put("berita_acara", BeritaAcaraSchema.normalize(baParsed))
            }
        }

        val rowsArr = JSONArray()
        val rCur = db.rawQuery("SELECT * FROM document_rows WHERE doc_id = ? ORDER BY row_id ASC", arrayOf(docId))
        rCur.use {
            while (it.moveToNext()) {
                val qtyRaw = it.getInt(it.getColumnIndexOrThrow("qty"))
                val rObj = JSONObject().apply {
                    val rid = it.getInt(it.getColumnIndexOrThrow("row_id"))
                    put("id", rid)
                    put("row_id", rid)
                    put("plu", it.getString(it.getColumnIndexOrThrow("plu")))
                    put("name", it.getString(it.getColumnIndexOrThrow("name")))
                    put("model_name", it.getString(it.getColumnIndexOrThrow("model_name")))
                    put("unit", it.getString(it.getColumnIndexOrThrow("unit")))
                    if (qtyRaw < 0) put("qty", JSONObject.NULL) else put("qty", qtyRaw)
                    put("conv", it.getString(it.getColumnIndexOrThrow("conv")))
                    put("batch", it.getString(it.getColumnIndexOrThrow("batch")))
                    put("exp_date", it.getString(it.getColumnIndexOrThrow("exp_date")))
                    put("keterangan", it.getString(it.getColumnIndexOrThrow("keterangan")))
                    put("conf", it.getString(it.getColumnIndexOrThrow("conf")))
                    put("status", it.getString(it.getColumnIndexOrThrow("status")))
                    put("candidates", JSONArray(it.getString(it.getColumnIndexOrThrow("candidates_json"))))
                    put("confs", JSONArray(it.getString(it.getColumnIndexOrThrow("confs_json"))))
                    put("note", it.getString(it.getColumnIndexOrThrow("note")))
                    put("qty_crop_url", it.getString(it.getColumnIndexOrThrow("qty_crop_url")))
                    put("row_crop_url", it.getString(it.getColumnIndexOrThrow("row_crop_url")))
                }
                rowsArr.put(rObj)
            }
        }
        docObj.put("rows", rowsArr)
        return docObj
    }

    fun updateRowFullAudit(docId: String, rowId: Int, fields: JSONObject): JSONObject? {
        val db = writableDatabase
        val cv = ContentValues().apply {
            put("plu", fields.optString("plu", "-"))
            put("name", fields.optString("name", "-"))
            put("model_name", fields.optString("model_name", "-"))
            put("unit", fields.optString("unit", "-"))
            val qVal = if (fields.isNull("qty")) -1 else fields.optInt("qty", -1)
            put("qty", qVal)
            put("conv", fields.optString("conv", "-"))
            put("batch", fields.optString("batch", "-"))
            put("exp_date", fields.optString("exp_date", "-"))
            put("keterangan", fields.optString("keterangan", "-"))
            put("status", "OPERATOR_CONFIRMED")
            put("conf", "100.0%")
        }
        db.update("document_rows", cv, "doc_id = ? AND row_id = ?", arrayOf(docId, rowId.toString()))
        val qVal = if (fields.isNull("qty")) -1 else fields.optInt("qty", -1)
        if (qVal > 0) recordSelfLearningSample(docId, rowId, qVal)
        recomputeDocTotals(docId)
        return getDocumentById(docId)
    }

    fun confirmRowQuick(docId: String, rowId: Int, confirmedQty: Int, note: String): JSONObject? {
        val db = writableDatabase
        val cv = ContentValues().apply {
            if (confirmedQty >= 0) put("qty", confirmedQty)
            put("status", "OPERATOR_CONFIRMED")
            put("conf", "100.0%")
            if (note.isNotBlank()) put("note", note)
        }
        val changed = db.update("document_rows", cv, "doc_id = ? AND row_id = ?", arrayOf(docId, rowId.toString()))
        if (changed <= 0) return null
        if (confirmedQty > 0) recordSelfLearningSample(docId, rowId, confirmedQty)
        recomputeDocTotals(docId)
        return getDocumentById(docId)
    }

    fun recordSelfLearningSample(docId: String, rowId: Int, qtyValue: Int) {
        if (qtyValue <= 0) return
        val db = writableDatabase
        var cropUrl = ""
        val cur = db.rawQuery(
            "SELECT qty_crop_url FROM document_rows WHERE doc_id = ? AND row_id = ?",
            arrayOf(docId, rowId.toString())
        )
        cur.use {
            if (it.moveToFirst()) cropUrl = it.getString(0) ?: ""
        }
        val rawPath = cropUrl.replace(Regex("qty_(\\d+)\\.png$"), "qty_raw_$1.png")
        val cv = ContentValues().apply {
            put("doc_id", docId)
            put("row_id", rowId)
            put("qty_value", qtyValue)
            put("sample_image_path", rawPath)
            put("created_at", System.currentTimeMillis())
        }
        db.insertWithOnConflict("self_learning_samples", null, cv, SQLiteDatabase.CONFLICT_REPLACE)
    }

    private fun recomputeDocTotals(docId: String) {
        val db = writableDatabase
        val cur = db.rawQuery("SELECT qty, status FROM document_rows WHERE doc_id = ?", arrayOf(docId))
        var totalQty = 0
        var quarCount = 0
        var totalRows = 0
        cur.use {
            while (it.moveToNext()) {
                totalRows++
                val q = it.getInt(0)
                val st = it.getString(1)
                if (q >= 0) totalQty += q
                if (st.contains("QUARANTINE") || q < 0) quarCount++
            }
        }
        val dv = ContentValues().apply {
            put("total_rows", totalRows)
            put("total_qty", totalQty)
            put("quarantined_count", quarCount)
        }
        db.update("documents", dv, "id = ?", arrayOf(docId))
    }

    fun updateBeritaAcara(docId: String, rawBa: JSONObject): JSONObject? {
        val norm = BeritaAcaraSchema.normalize(rawBa)
        val db = writableDatabase
        val cv = ContentValues().apply {
            put("berita_acara_json", norm.toString())
            val jam = norm.optString("jam_cetak", "")
            if (jam.isNotBlank()) put("signature", jam)
        }
        db.update("documents", cv, "id = ?", arrayOf(docId))
        return getDocumentById(docId)
    }

    fun listDocuments(): JSONArray {
        val arr = JSONArray()
        val cur = readableDatabase.rawQuery(
            "SELECT id, name, filename, image_path, signature, total_rows, total_qty, quarantined_count, created_at FROM documents ORDER BY created_at DESC LIMIT 40",
            null
        )
        cur.use {
            while (it.moveToNext()) {
                arr.put(JSONObject().apply {
                    put("id", it.getString(0))
                    put("name", it.getString(1))
                    put("filename", it.getString(2))
                    put("image_path", it.getString(3))
                    put("image_url", it.getString(3))
                    put("signature", it.getString(4))
                    put("total_rows", it.getInt(5))
                    put("total_qty", it.getInt(6))
                    put("quarantined_count", it.getInt(7))
                    put("created_at", it.getLong(8))
                })
            }
        }
        return arr
    }

    fun finalizeDocument(docId: String, operatorName: String, auditStatus: String): JSONObject? {
        val doc = getDocumentById(docId) ?: return null
        val db = writableDatabase
        val cv = ContentValues().apply {
            put("doc_id", docId)
            put("doc_name", doc.optString("name", docId))
            put("operator_name", operatorName)
            put("signature", doc.optString("signature", "-"))
            put("total_rows", doc.optInt("total_rows", 0))
            put("total_qty", doc.optInt("total_qty", 0))
            put("audit_status", auditStatus)
            put("rows_json", (doc.optJSONArray("rows") ?: JSONArray()).toString())
            put("berita_acara_json", (doc.optJSONObject("berita_acara") ?: BeritaAcaraSchema.defaultJson()).toString())
            put("verified_at", System.currentTimeMillis())
        }
        db.insertWithOnConflict("verified_returs", null, cv, SQLiteDatabase.CONFLICT_REPLACE)
        return JSONObject().apply {
            put("status", "finalized")
            put("doc_id", docId)
            put("total_qty", doc.optInt("total_qty", 0))
            put("audit_status", auditStatus)
        }
    }

    fun listVerifiedReturs(): JSONArray {
        val arr = JSONArray()
        val cur = readableDatabase.rawQuery(
            "SELECT doc_id, doc_name, operator_name, signature, total_rows, total_qty, audit_status, verified_at FROM verified_returs ORDER BY verified_at DESC LIMIT 30",
            null
        )
        cur.use {
            while (it.moveToNext()) {
                arr.put(JSONObject().apply {
                    put("doc_id", it.getString(0))
                    put("doc_name", it.getString(1))
                    put("operator_name", it.getString(2))
                    put("signature", it.getString(3))
                    put("total_rows", it.getInt(4))
                    put("total_qty", it.getInt(5))
                    put("audit_status", it.getString(6))
                    put("verified_at", it.getLong(7))
                })
            }
        }
        return arr
    }

    fun deleteDocument(docId: String): Boolean {
        val rows = writableDatabase.delete("documents", "id = ?", arrayOf(docId))
        writableDatabase.delete("document_rows", "doc_id = ?", arrayOf(docId))
        return rows > 0
    }

    fun deleteVerifiedRetur(docId: String): Boolean {
        return writableDatabase.delete("verified_returs", "doc_id = ?", arrayOf(docId)) > 0
    }

    fun getVerifiedReturById(docId: String): JSONObject? {
        val cur = readableDatabase.rawQuery(
            "SELECT doc_id, doc_name, operator_name, signature, total_rows, total_qty, audit_status, rows_json, berita_acara_json, verified_at FROM verified_returs WHERE doc_id = ?",
            arrayOf(docId)
        )
        return cur.use {
            if (!it.moveToFirst()) return null
            val rowsArr = try { JSONArray(it.getString(7)) } catch (_: Exception) { JSONArray() }
            val baObj = try { JSONObject(it.getString(8)) } catch (_: Exception) { null }
            JSONObject().apply {
                put("id", it.getString(0))
                put("doc_id", it.getString(0))
                put("name", it.getString(1))
                put("operator_name", it.getString(2))
                put("signature", it.getString(3))
                put("total_rows", it.getInt(4))
                put("total_qty", it.getInt(5))
                put("audit_status", it.getString(6))
                put("rows", rowsArr)
                put("berita_acara", BeritaAcaraSchema.normalize(baObj))
                put("verified_at", it.getLong(9))
            }
        }
    }

    fun listSelfLearningSamples(limit: Int = 50): JSONArray {
        val arr = JSONArray()
        val cur = readableDatabase.rawQuery(
            "SELECT id, doc_id, row_id, qty_value, sample_image_path, created_at FROM self_learning_samples ORDER BY created_at DESC LIMIT ?",
            arrayOf(limit.toString())
        )
        cur.use {
            while (it.moveToNext()) {
                val imgPath = it.getString(4) ?: ""
                arr.put(JSONObject().apply {
                    put("id", it.getInt(0))
                    put("doc_id", it.getString(1))
                    put("row_id", it.getInt(2))
                    put("qty_value", it.getInt(3))
                    put("label_text", it.getInt(3).toString())
                    put("sample_image_path", imgPath)
                    put("image_url", if (imgPath.startsWith("/")) imgPath else "/$imgPath")
                    put("created_at", it.getLong(5))
                })
            }
        }
        return arr
    }

    fun selfLearningCount(): Int {
        val cur = readableDatabase.rawQuery("SELECT COUNT(*) FROM self_learning_samples", null)
        return cur.use { if (it.moveToFirst()) it.getInt(0) else 0 }
    }

    fun getMasterCatalog(): JSONArray {
        val db = readableDatabase
        seedCatalogIfEmpty(writableDatabase)
        val arr = JSONArray()
        val cur = db.rawQuery("SELECT plu, name, unit, standard_conv FROM master_catalog ORDER BY name ASC", null)
        cur.use {
            while (it.moveToNext()) {
                arr.put(JSONObject().apply {
                    put("plu", it.getString(0))
                    put("name", it.getString(1))
                    put("unit", it.getString(2))
                    put("standard_conv", it.getString(3))
                })
            }
        }
        return arr
    }

    fun addCatalogItem(plu: String, name: String, unit: String = "BAG", standardConv: String = "1 * 1"): JSONObject {
        val cleanPlu = plu.trim()
        val cleanName = name.trim().uppercase()
        val cleanUnit = unit.trim().uppercase().ifEmpty { "BAG" }
        val cleanConv = standardConv.trim().ifEmpty { "1 * 1" }
        require(cleanPlu.isNotEmpty() && cleanName.isNotEmpty()) { "PLU dan Nama Produk wajib diisi" }

        val cv = ContentValues().apply {
            put("plu", cleanPlu)
            put("name", cleanName)
            put("unit", cleanUnit)
            put("standard_conv", cleanConv)
        }
        writableDatabase.insertWithOnConflict("master_catalog", null, cv, SQLiteDatabase.CONFLICT_REPLACE)
        return JSONObject().apply {
            put("plu", cleanPlu)
            put("name", cleanName)
            put("unit", cleanUnit)
            put("standard_conv", cleanConv)
        }
    }

    fun deleteCatalogItem(plu: String): Boolean {
        val rows = writableDatabase.delete("master_catalog", "plu = ?", arrayOf(plu.trim()))
        return rows > 0
    }

    fun addDocumentRow(docId: String, fields: JSONObject): JSONObject? {
        if (getDocumentById(docId) == null) return null
        val db = writableDatabase
        val nextRowId = db.rawQuery(
            "SELECT COALESCE(MAX(row_id), 0) FROM document_rows WHERE doc_id = ?",
            arrayOf(docId)
        ).use { if (it.moveToFirst()) it.getInt(0) + 1 else 1 }

        val plu = fields.optString("plu", "-").trim().ifEmpty { "-" }
        val name = fields.optString("name", "-").trim().ifEmpty { "-" }
        val unit = fields.optString("unit", "BAG").trim().ifEmpty { "BAG" }
        val conv = fields.optString("conv", "1 * 1").trim().ifEmpty { "1 * 1" }
        val batch = fields.optString("batch", "-").trim().ifEmpty { "-" }
        val expDate = fields.optString("exp_date", "-").trim().ifEmpty { "-" }
        val keterangan = fields.optString("keterangan", "-").trim().ifEmpty { "-" }
        val qtyVal = if (fields.isNull("qty")) -1 else fields.optInt("qty", -1)
        val status = if (qtyVal >= 0) "OPERATOR_CONFIRMED" else "QUARANTINE_REVIEW"
        val note = fields.optString("note", "").trim().ifEmpty {
            if (qtyVal >= 0) "Tambah baris manual operator: $name | Qty=$qtyVal" else "Baris manual — perlu cek"
        }

        val cv = ContentValues().apply {
            put("doc_id", docId)
            put("row_id", nextRowId)
            put("plu", plu)
            put("name", name)
            put("model_name", "-")
            put("unit", unit)
            put("qty", qtyVal)
            put("conv", conv)
            put("batch", batch)
            put("exp_date", expDate)
            put("keterangan", keterangan)
            put("conf", if (qtyVal >= 0) "100.0%" else "0.0%")
            put("status", status)
            put("candidates_json", "[]")
            put("confs_json", "[]")
            put("note", note)
            put("qty_crop_url", "")
            put("row_crop_url", "")
        }
        db.insert("document_rows", null, cv)

        val cur = db.rawQuery(
            "SELECT COUNT(*), SUM(CASE WHEN qty >= 0 THEN qty ELSE 0 END), COUNT(CASE WHEN status LIKE '%QUARANTINE%' OR qty < 0 THEN 1 END) FROM document_rows WHERE doc_id = ?",
            arrayOf(docId)
        )
        var tRows = 0
        var tQty = 0
        var qCnt = 0
        cur.use {
            if (it.moveToFirst()) {
                tRows = it.getInt(0)
                tQty = it.getInt(1)
                qCnt = it.getInt(2)
            }
        }
        db.update("documents", ContentValues().apply {
            put("total_rows", tRows)
            put("total_qty", tQty)
            put("quarantined_count", qCnt)
        }, "id = ?", arrayOf(docId))

        return JSONObject().apply {
            put("row_id", nextRowId)
            put("document", getDocumentById(docId))
        }
    }
}
