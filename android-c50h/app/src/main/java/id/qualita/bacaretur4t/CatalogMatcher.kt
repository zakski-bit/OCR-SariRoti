package id.qualita.bacaretur4t

import org.json.JSONArray
import java.util.Locale
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

class CatalogMatcher(private val items: List<CatalogItem>) {

    companion object {
        fun fromJsonString(jsonStr: String): CatalogMatcher {
            val arr = JSONArray(jsonStr)
            val list = ArrayList<CatalogItem>(arr.length())
            for (i in 0 until arr.length()) {
                val o = arr.getJSONObject(i)
                list.add(
                    CatalogItem(
                        plu = o.optString("plu", "").trim(),
                        name = o.optString("name", "").trim(),
                        unit = o.optString("unit", "BAG").trim(),
                        standardConv = o.optString("standard_conv", "1 * 1").trim()
                    )
                )
            }
            return CatalogMatcher(list)
        }

        fun normalizeProductText(raw: String): String {
            return raw.uppercase(Locale.ROOT)
                .replace(Regex("[^A-Z0-9\\s]"), " ")
                .replace(Regex("\\s+"), " ")
                .trim()
        }

        /**
         * Strips spaces/punctuation, removes trailing unit glue (BAG/PCS/BA/EA),
         * and normalizes common dot-matrix OCR substitutions so spaceless PP-OCRv4 outputs
         * like 'SARIROTISWCHOCOBLAST45G' or 'SARIKUEWAFFLEORI3SG' match catalog cleanly.
         */
        fun compactDotMatrix(raw: String): String {
            var s = raw.uppercase(Locale.ROOT)
                .replace(Regex("[:;,\\s.]+\\b(?:BAG|BA|EA|EAG|PCS|BOX|CTN)\\b.*$"), "")
                .replace(Regex("[^A-Z0-9]"), "")
            // Strip glued trailing unit suffix (e.g. ...69GBAG, ...53GBAG, ...45GEA)
            s = s.replace(Regex("(?:BAG|EAG|PCS|EA|BA)$"), "")
            // Common dot-matrix prefix & character confusions
            s = s.replace(Regex("^(?:GARI|BARI|SAR1|SARI)R[O0]M"), "SARIROTI")
            s = s.replace(Regex("^(?:GARI|BARI|SAR1)R[O0]T[I17]"), "SARIROTI")
            s = s.replace("SARIROT1", "SARIROTI").replace("SARIROT7", "SARIROTI")
            // Weight/digit confusions near 'G' (3SG->35G, 4SG->45G, 3SOG->360G, G5G->55G, S3G->53G)
            s = s.replace("3SOG", "360G")
                .replace("3SG", "35G")
                .replace("4SG", "45G")
                .replace("G5G", "55G")
                .replace("S3G", "53G")
                .replace("S5G", "55G")
                .replace("SOSEK", "SOBEK")
                .replace("CCKLAT", "COKLAT")
                .replace("GOKLAT", "COKLAT")
                .replace("KEJL", "KEJU")
                .replace("KASLR", "KASUR")
                .replace("NRIM", "KRIM")
                .replace("2DPERCRM", "ZUPERCRM")
                .replace("MEOAN", "MEDAN")
                .replace("DORAYAN", "DORAYAKI")
            return s
        }

        /** Strip generic brand prefix so variant tokens drive similarity cleanly. */
        private fun stripBrandPrefix(compact: String): String {
            return compact
                .replace(Regex("^SARI(?:ROTI|KUE)"), "")
                .ifEmpty { compact }
        }

        private fun trigrams(text: String): Map<String, Int> {
            val padded = "  $text "
            val map = HashMap<String, Int>()
            if (padded.length < 3) return map
            for (i in 0..padded.length - 3) {
                val tg = padded.substring(i, i + 3)
                map[tg] = (map[tg] ?: 0) + 1
            }
            return map
        }

        private fun cosineSim(a: Map<String, Int>, b: Map<String, Int>): Double {
            if (a.isEmpty() || b.isEmpty()) return 0.0
            var dot = 0.0
            var normA = 0.0
            var normB = 0.0
            for ((k, v) in a) {
                normA += v * v
                val bv = b[k]
                if (bv != null) dot += v * bv
            }
            for ((_, v) in b) normB += v * v
            val denom = sqrt(normA) * sqrt(normB)
            return if (denom > 0.0) dot / denom else 0.0
        }

        private fun levenshteinSim(s1: String, s2: String): Double {
            if (s1 == s2) return 1.0
            if (s1.isEmpty() || s2.isEmpty()) return 0.0
            val n = s1.length
            val m = s2.length
            var prev = IntArray(m + 1) { it }
            var curr = IntArray(m + 1)
            for (i in 1..n) {
                curr[0] = i
                val c1 = s1[i - 1]
                for (j in 1..m) {
                    val cost = if (c1 == s2[j - 1]) 0 else 1
                    curr[j] = min(min(prev[j] + 1, curr[j - 1] + 1), prev[j - 1] + cost)
                }
                val tmp = prev
                prev = curr
                curr = tmp
            }
            return max(0.0, 1.0 - prev[m].toDouble() / max(n, m).toDouble())
        }
    }

    data class MatchResult(
        val item: CatalogItem?,
        val score: Double,
        val margin: Double,
        val matchedByPlu: Boolean,
        val pluMismatch: Boolean = false
    )

    private val normalizedNames = items.map { normalizeProductText(it.name) }
    private val itemTrigrams = normalizedNames.map { trigrams(it) }
    private val compactNames = items.map { compactDotMatrix(it.name) }
    private val variantNames = compactNames.map { stripBrandPrefix(it) }
    private val variantTrigrams = variantNames.map { trigrams(it) }

    private fun matchByNameOnly(rawName: String): MatchResult {
        val normQuery = normalizeProductText(rawName)
        val compactQ = compactDotMatrix(rawName)
        if (normQuery.length < 3 && compactQ.length < 3) return MatchResult(null, 0.0, 0.0, false)

        val varQ = stripBrandPrefix(compactQ)
        val qTrigrams = trigrams(normQuery)
        val qVarTrigrams = trigrams(varQ)
        val qTokens = normQuery.split(' ').filter { it.length >= 2 }.toSet()

        var bestIdx = -1
        var bestScore = 0.0
        var secondScore = 0.0

        for (i in items.indices) {
            // 1. Spaceless variant score (handles PP-OCRv4 glued strings like 'SARIROTISWCHOCOBLAST45G')
            val varTri = cosineSim(qVarTrigrams, variantTrigrams[i])
            val varLev = levenshteinSim(varQ, variantNames[i])
            val compactFullLev = levenshteinSim(compactQ, compactNames[i])
            val spacelessScore = max(0.55 * varTri + 0.45 * varLev, compactFullLev)

            // 2. Spaced token + trigram score
            val triScore = cosineSim(qTrigrams, itemTrigrams[i])
            val iTokens = normalizedNames[i].split(' ').filter { it.length >= 2 }.toSet()
            val overlap = if (qTokens.isNotEmpty() && iTokens.isNotEmpty()) {
                qTokens.intersect(iTokens).size.toDouble() / maxOf(qTokens.size, iTokens.size).toDouble()
            } else 0.0
            val spacedScore = 0.65 * triScore + 0.35 * overlap

            val score = max(spacelessScore, spacedScore)
            if (score > bestScore) {
                secondScore = bestScore
                bestScore = score
                bestIdx = i
            } else if (score > secondScore) {
                secondScore = score
            }
        }
        return if (bestIdx >= 0 && bestScore >= 0.42) {
            MatchResult(items[bestIdx], bestScore, bestScore - secondScore, false)
        } else {
            MatchResult(null, bestScore, 0.0, false)
        }
    }

    fun match(pluHint: String, nameHint: String): MatchResult {
        val digits = pluHint.filter { it.isDigit() }
        val nameRes = if (nameHint.length >= 4) matchByNameOnly(nameHint) else null

        if (digits.length >= 4) {
            val exact = items.firstOrNull { it.plu == digits }
            if (exact != null) {
                if (nameRes?.item != null && nameRes.score >= 0.78 && nameRes.item.plu != exact.plu) {
                    return MatchResult(nameRes.item, nameRes.score, nameRes.margin, false, pluMismatch = true)
                }
                return MatchResult(exact, 1.0, 1.0, true)
            }

            val suffixMatches = items.filter { it.plu.endsWith(digits) }
            if (suffixMatches.size == 1) {
                val suf = suffixMatches[0]
                if (nameRes?.item != null && nameRes.score >= 0.78 && nameRes.item.plu != suf.plu) {
                    return MatchResult(nameRes.item, nameRes.score, nameRes.margin, false, pluMismatch = true)
                }
                return MatchResult(suf, 0.96, 0.50, true)
            }
        }

        return nameRes ?: matchByNameOnly(nameHint)
    }
}
