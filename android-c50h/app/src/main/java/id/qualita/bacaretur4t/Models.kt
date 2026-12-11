package id.qualita.bacaretur4t

import org.json.JSONArray
import org.json.JSONObject

data class CatalogItem(
    val plu: String,
    val name: String,
    val unit: String,
    val standardConv: String = "1 * 1"
)

data class OcrBox(
    val ymin: Float,
    val xmin: Float,
    val ymax: Float,
    val xmax: Float,
    val text: String,
    val conf: Float
) {
    val xc: Float get() = 0.5f * (xmin + xmax)
    val yc: Float get() = 0.5f * (ymin + ymax)
    val w: Float get() = (xmax - xmin).coerceAtLeast(1f)
    val h: Float get() = (ymax - ymin).coerceAtLeast(1f)
}

object BeritaAcaraSchema {
    fun defaultJson(): JSONObject {
        val sigs = JSONObject()
        sigs.put("dibuat", JSONObject().apply {
            put("label", "Dibuat Oleh")
            put("role", "Operator Retur Gudang")
            put("name", "")
            put("image_data", "")
        })
        sigs.put("disetujui", JSONObject().apply {
            put("label", "Disetujui Oleh")
            put("role", "Kepala Distribusi & Logistik")
            put("name", "")
            put("image_data", "")
        })
        sigs.put("diterima", JSONObject().apply {
            put("label", "Diterima Oleh")
            put("role", "Penerima / QC Gudang")
            put("name", "")
            put("image_data", "")
        })
        return JSONObject().apply {
            put("nomor_tpp", "")
            put("nama_wh", "")
            put("tgl_retur", "")
            put("telepon", "")
            put("jam_cetak", "")
            put("tempat", "")
            put("hari", "")
            put("tanggal_ttd", "")
            put("signatures", sigs)
        }
    }

    fun normalize(raw: JSONObject?): JSONObject {
        val out = defaultJson()
        if (raw == null) return out
        val keys = listOf("nomor_tpp", "nama_wh", "tgl_retur", "telepon", "jam_cetak", "tempat", "hari", "tanggal_ttd")
        for (k in keys) {
            if (raw.has(k) && !raw.isNull(k)) {
                out.put(k, raw.optString(k, "").trim())
            }
        }
        val rawSigs = raw.optJSONObject("signatures") ?: return out
        val outSigs = out.getJSONObject("signatures")
        for (slotKey in listOf("dibuat", "disetujui", "diterima")) {
            val sIn = rawSigs.optJSONObject(slotKey) ?: continue
            val sOut = outSigs.getJSONObject(slotKey)
            val lbl = sIn.optString("label", sOut.getString("label")).trim()
            if (lbl.isNotEmpty()) sOut.put("label", lbl)
            if (sIn.has("role") && !sIn.isNull("role")) sOut.put("role", sIn.optString("role", "").trim())
            sOut.put("name", sIn.optString("name", "").trim())
            sOut.put("image_data", sIn.optString("image_data", "").trim())
        }
        return out
    }
}
