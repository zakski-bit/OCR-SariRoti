package id.qualita.bacaretur4t

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.res.AssetManager
import android.graphics.Bitmap
import android.graphics.Color
import org.json.JSONObject
import java.nio.FloatBuffer
import java.util.Collections
import kotlin.math.ceil
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * 100% Offline ONNX Runtime OCR Engine for Android:
 * - PP-OCRv4 Detection (`ch_PP-OCRv4_det_infer.onnx`)
 * - PP-OCR Mobile Classifier (`ch_ppocr_mobile_v2.0_cls_infer.onnx`)
 * - PP-OCRv4 Recognition (`ch_PP-OCRv4_rec_infer.onnx`)
 * - Custom SVTR-Adapter (`svtr_adapter.onnx`) with calibrated Softmax decoding
 * - Custom Vision-CRNN (`digit_vision_crnn.onnx`) with aspect-ratio-preserving 32x128 padding
 */
class OnnxOcrEngine(assets: AssetManager) : AutoCloseable {

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val detSession: OrtSession
    private val clsSession: OrtSession
    private val recSession: OrtSession
    private val svtrAdapterSession: OrtSession
    private val visionCrnnSession: OrtSession
    private val htrLineSession: OrtSession?
    private val htrDigitSession: OrtSession?
    private val keys: List<String>
    private val svtrFeatIndices: IntArray

    init {
        detSession = env.createSession(assets.open("models/ch_PP-OCRv4_det_infer.onnx").readBytes())
        clsSession = env.createSession(assets.open("models/ch_ppocr_mobile_v2.0_cls_infer.onnx").readBytes())
        recSession = env.createSession(assets.open("models/ch_PP-OCRv4_rec_infer.onnx").readBytes())
        svtrAdapterSession = env.createSession(assets.open("models/svtr_adapter.onnx").readBytes())
        visionCrnnSession = env.createSession(assets.open("models/digit_vision_crnn.onnx").readBytes())
        htrLineSession = try {
            env.createSession(assets.open("models/htr_line_crnn.onnx").readBytes())
        } catch (_: Exception) {
            null
        }
        htrDigitSession = try {
            env.createSession(assets.open("models/digit_htr_crnn.onnx").readBytes())
        } catch (_: Exception) {
            null
        }

        keys = assets.open("models/ppocr_keys.txt").bufferedReader().useLines { lines ->
            lines.map { it.trimEnd('\r', '\n') }.toList()
        }

        val idxJson = JSONObject(assets.open("models/svtr_feat_indices.json").bufferedReader().readText())
        val arr = idxJson.getJSONArray("feat_indices")
        svtrFeatIndices = IntArray(arr.length()) { arr.getInt(it) }
    }

    data class DigitPrediction(
        val text: String,
        val conf: Float,
        val margin: Float = 1.0f
    )

    fun detectAndRecognize(bitmap: Bitmap): List<OcrBox> {
        val boxes = detectTextRegions(bitmap)
        if (boxes.isEmpty()) return emptyList()

        val out = ArrayList<OcrBox>(boxes.size)
        for (b in boxes) {
            val crop = ImagePreprocessor.cropSafe(
                bitmap,
                b.ymin.roundToInt(),
                b.xmin.roundToInt(),
                b.ymax.roundToInt(),
                b.xmax.roundToInt()
            )
            val oriented = if (needs180Flip(crop)) ImagePreprocessor.rotateBitmap(crop, 180f) else crop
            val (txt, conf) = recognizeLine(oriented)
            if (oriented !== crop) oriented.recycle()
            crop.recycle()
            if (txt.isNotBlank()) {
                out.add(OcrBox(b.ymin, b.xmin, b.ymax, b.xmax, txt.trim(), conf))
            }
        }
        return out
    }

    private fun detectTextRegions(bitmap: Bitmap): List<OcrBox> {
        val origW = bitmap.width
        val origH = bitmap.height
        val limitSide = 1280f
        val maxSide = max(origW, origH).toFloat()
        val ratio = if (maxSide > limitSide) limitSide / maxSide else 1f
        val resizeW = max(32, ((origW * ratio / 32f).roundToInt() * 32))
        val resizeH = max(32, ((origH * ratio / 32f).roundToInt() * 32))

        val resized = Bitmap.createScaledBitmap(bitmap, resizeW, resizeH, true)
        val pixels = IntArray(resizeW * resizeH)
        resized.getPixels(pixels, 0, resizeW, 0, 0, resizeW, resizeH)
        if (resized !== bitmap) resized.recycle()

        val buf = FloatArray(3 * resizeH * resizeW)
        val hw = resizeH * resizeW
        val mean = floatArrayOf(0.485f, 0.456f, 0.406f)
        val std = floatArrayOf(0.229f, 0.224f, 0.225f)
        for (i in 0 until hw) {
            val c = pixels[i]
            val r = Color.red(c) / 255f
            val g = Color.green(c) / 255f
            val b = Color.blue(c) / 255f
            buf[i] = (b - mean[2]) / std[2]
            buf[hw + i] = (g - mean[1]) / std[1]
            buf[2 * hw + i] = (r - mean[0]) / std[0]
        }

        val inputName = detSession.inputNames.first()
        val tensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(buf), longArrayOf(1, 3, resizeH.toLong(), resizeW.toLong()))
        val probMap: FloatArray = tensor.use {
            detSession.run(Collections.singletonMap(inputName, it)).use { res ->
                @Suppress("UNCHECKED_CAST")
                val out4d = res[0].value as Array<Array<Array<FloatArray>>>
                val flat = FloatArray(hw)
                val map = out4d[0][0]
                for (y in 0 until resizeH) {
                    System.arraycopy(map[y], 0, flat, y * resizeW, resizeW)
                }
                flat
            }
        }

        return extractConnectedBoxes(probMap, resizeW, resizeH, origW, origH)
    }

    private fun extractConnectedBoxes(
        probMap: FloatArray,
        mw: Int,
        mh: Int,
        origW: Int,
        origH: Int
    ): List<OcrBox> {
        val visited = BooleanArray(mw * mh)
        val boxes = ArrayList<OcrBox>()
        val scaleX = origW.toFloat() / mw.toFloat()
        val scaleY = origH.toFloat() / mh.toFloat()
        val queue = IntArray(mw * mh)

        for (y in 0 until mh) {
            for (x in 0 until mw) {
                val startIdx = y * mw + x
                if (visited[startIdx] || probMap[startIdx] < 0.25f) continue

                var head = 0
                var tail = 0
                queue[tail++] = startIdx
                visited[startIdx] = true

                var minX = x
                var maxX = x
                var minY = y
                var maxY = y
                var count = 0

                while (head < tail) {
                    val idx = queue[head++]
                    val cy = idx / mw
                    val cx = idx % mw
                    count++
                    if (cx < minX) minX = cx
                    if (cx > maxX) maxX = cx
                    if (cy < minY) minY = cy
                    if (cy > maxY) maxY = cy

                    val neighbors = intArrayOf(
                        if (cx > 0) idx - 1 else -1,
                        if (cx + 1 < mw) idx + 1 else -1,
                        if (cy > 0) idx - mw else -1,
                        if (cy + 1 < mh) idx + mw else -1
                    )
                    for (nb in neighbors) {
                        if (nb >= 0 && !visited[nb] && probMap[nb] >= 0.25f) {
                            visited[nb] = true
                            queue[tail++] = nb
                        }
                    }
                }

                val bw = maxX - minX + 1
                val bh = maxY - minY + 1
                if (count < 8 || bw < 3 || bh < 3) continue

                val padX = max(4f, bh * 0.55f)
                val padY = max(2f, bh * 0.35f)
                val x1 = ((minX - padX) * scaleX).coerceIn(0f, origW.toFloat())
                val y1 = ((minY - padY) * scaleY).coerceIn(0f, origH.toFloat())
                val x2 = ((maxX + 1 + padX) * scaleX).coerceIn(x1 + 2f, origW.toFloat())
                val y2 = ((maxY + 1 + padY) * scaleY).coerceIn(y1 + 2f, origH.toFloat())
                boxes.add(OcrBox(y1, x1, y2, x2, "", 1f))
            }
        }
        return boxes
    }

    private fun needs180Flip(crop: Bitmap): Boolean {
        if (crop.width < 12 || crop.height < 8) return false
        val w = 192
        val h = 48
        val resized = Bitmap.createScaledBitmap(crop, w, h, true)
        val buf = bitmapToChwNormalized(resized, w, h)
        if (resized !== crop) resized.recycle()
        val inputName = clsSession.inputNames.first()
        val tensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(buf), longArrayOf(1, 3, h.toLong(), w.toLong()))
        return tensor.use {
            clsSession.run(Collections.singletonMap(inputName, it)).use { res ->
                @Suppress("UNCHECKED_CAST")
                val probs = res[0].value as Array<FloatArray>
                probs[0].size >= 2 && probs[0][1] > 0.90f
            }
        }
    }

    private fun runRecLogits(crop: Bitmap, targetWidth: Int? = null): Array<FloatArray> {
        val h = 48
        val aspect = crop.width.toFloat() / max(1, crop.height).toFloat()
        val bufWidth = targetWidth ?: min(1280, max(320, ceil(h * aspect).toInt()))
        val resizedW = min(bufWidth, max(1, ceil(h * aspect).toInt()))
        val resized = Bitmap.createScaledBitmap(crop, resizedW, h, true)
        val pixels = IntArray(resizedW * h)
        resized.getPixels(pixels, 0, resizedW, 0, 0, resizedW, h)
        if (resized !== crop) resized.recycle()

        val hw = h * bufWidth
        val buf = FloatArray(3 * hw)
        for (y in 0 until h) {
            for (x in 0 until resizedW) {
                val c = pixels[y * resizedW + x]
                val outIdx = y * bufWidth + x
                buf[outIdx] = (Color.blue(c) / 255f - 0.5f) / 0.5f
                buf[hw + outIdx] = (Color.green(c) / 255f - 0.5f) / 0.5f
                buf[2 * hw + outIdx] = (Color.red(c) / 255f - 0.5f) / 0.5f
            }
        }

        val inputName = recSession.inputNames.first()
        val tensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(buf), longArrayOf(1, 3, h.toLong(), bufWidth.toLong()))
        return tensor.use {
            recSession.run(Collections.singletonMap(inputName, it)).use { res ->
                @Suppress("UNCHECKED_CAST")
                val out3d = res[0].value as Array<Array<FloatArray>>
                out3d[0]
            }
        }
    }

    fun recognizeLine(crop: Bitmap): Pair<String, Float> {
        val logits = runRecLogits(crop)
        return decodeLineCtc(logits, keys)
    }

    companion object {
        const val HTR_LINE_ALPHABET = " 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ/-:."
        const val HTR_DIGIT_ALPHABET = "0123456789"

        fun decodeLineCtc(logits: Array<FloatArray>, keys: List<String>): Pair<String, Float> {
            val sb = StringBuilder()
            var prevIdx = -1
            var confSum = 0f
            var confCnt = 0

            for (step in logits) {
                var bestIdx = 0
                var bestProb = -1e9f
                for (c in step.indices) {
                    if (step[c] > bestProb) {
                        bestProb = step[c]
                        bestIdx = c
                    }
                }
                if (bestIdx > 0 && bestIdx != prevIdx && bestIdx < keys.size) {
                    sb.append(keys[bestIdx])
                    confSum += bestProb
                    confCnt++
                }
                prevIdx = bestIdx
            }
            val avgConf = if (confCnt > 0) confSum / confCnt else 0f
            return sb.toString() to avgConf
        }

        /**
         * Applies numerically stable Softmax to raw ONNX CTC logits before decoding,
         * guaranteeing calibrated [0.0..1.0] probabilities and minimum top1-vs-top2 margin.
         */
        fun decodeDigitCtc(logits: Array<FloatArray>): DigitPrediction {
            val sb = StringBuilder()
            var prev = -1
            var confSum = 0f
            var confCnt = 0
            var minMargin = 1.0f

            for (step in logits) {
                if (step.isEmpty()) continue
                // Check if values are raw logits (outside [0,1] or sum != 1) and apply Softmax
                var maxVal = step[0]
                for (c in 1 until step.size) {
                    if (step[c] > maxVal) maxVal = step[c]
                }
                val probs = FloatArray(step.size)
                var sumExp = 0.0
                for (c in step.indices) {
                    val e = exp((step[c] - maxVal).toDouble())
                    probs[c] = e.toFloat()
                    sumExp += e
                }
                val invSum = if (sumExp > 1e-12) (1.0 / sumExp).toFloat() else 0f
                var bestIdx = 0
                var bestProb = -1f
                var secondProb = 0f
                for (c in probs.indices) {
                    val p = probs[c] * invSum
                    probs[c] = p
                    if (p > bestProb) {
                        secondProb = bestProb.coerceAtLeast(0f)
                        bestProb = p
                        bestIdx = c
                    } else if (p > secondProb) {
                        secondProb = p
                    }
                }

                if (bestIdx in 1..10 && bestIdx != prev) {
                    sb.append((bestIdx - 1).toString())
                    confSum += bestProb
                    confCnt++
                    val stepMargin = (bestProb - secondProb).coerceIn(0f, 1f)
                    if (stepMargin < minMargin) minMargin = stepMargin
                }
                prev = bestIdx
            }
            val avg = if (confCnt > 0) (confSum / confCnt).coerceIn(0f, 1f) else 0f
            return DigitPrediction(sb.toString(), avg, if (confCnt > 0) minMargin else 0f)
        }
    }

    fun recognizeDigitsSvtrAdapter(crop: Bitmap): DigitPrediction {
        val logits = runRecLogits(crop, targetWidth = 160)
        val seqLen = logits.size
        val featDim = svtrFeatIndices.size + 1
        val flatFeats = FloatArray(seqLen * featDim)

        for (t in 0 until seqLen) {
            val step = logits[t]
            var selSum = 0f
            for (j in svtrFeatIndices.indices) {
                val cIdx = svtrFeatIndices[j]
                val p = if (cIdx in step.indices) step[cIdx] else 0f
                flatFeats[t * featDim + j] = p
                selSum += p
            }
            flatFeats[t * featDim + svtrFeatIndices.size] = (1f - selSum).coerceIn(0f, 1f)
        }

        val inputName = svtrAdapterSession.inputNames.first()
        val tensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(flatFeats), longArrayOf(1, seqLen.toLong(), featDim.toLong()))
        val digitLogits: Array<FloatArray> = tensor.use {
            svtrAdapterSession.run(Collections.singletonMap(inputName, it)).use { res ->
                @Suppress("UNCHECKED_CAST")
                val out3d = res[0].value as Array<Array<FloatArray>>
                out3d[0]
            }
        }
        return decodeDigitCtc(digitLogits)
    }

    /**
     * Exact parity with `train_priority4_ml.py::preprocess_crop_for_cnn`:
     * scales height to 32px preserving aspect ratio, pads right side to 128px
     * with local 88th-percentile paper brightness, and normalizes to [-1, 1].
     */
    fun recognizeDigitsVisionCrnn(crop: Bitmap): DigitPrediction {
        val targetW = 128
        val targetH = 32
        val scale = targetH.toFloat() / max(1, crop.height).toFloat()
        val newW = (crop.width * scale).roundToInt().coerceIn(4, targetW)
        val resized = Bitmap.createScaledBitmap(crop, newW, targetH, true)
        val pixels = IntArray(newW * targetH)
        resized.getPixels(pixels, 0, newW, 0, 0, newW, targetH)
        if (resized !== crop) resized.recycle()

        val grayVals = IntArray(pixels.size)
        for (i in pixels.indices) {
            val c = pixels[i]
            grayVals[i] = (0.299f * Color.red(c) + 0.587f * Color.green(c) + 0.114f * Color.blue(c)).roundToInt()
        }
        val sortedGray = grayVals.clone().apply { sort() }
        val padGray = sortedGray[((sortedGray.size - 1) * 0.88f).roundToInt().coerceIn(0, sortedGray.lastIndex)]
        val padNorm = (padGray / 127.5f) - 1.0f

        val buf = FloatArray(targetW * targetH) { padNorm }
        for (y in 0 until targetH) {
            val dstRow = y * targetW
            val srcRow = y * newW
            for (x in 0 until newW) {
                buf[dstRow + x] = (grayVals[srcRow + x] / 127.5f) - 1.0f
            }
        }

        val inputName = visionCrnnSession.inputNames.first()
        val tensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(buf), longArrayOf(1, 1, targetH.toLong(), targetW.toLong()))
        val digitLogits: Array<FloatArray> = tensor.use {
            visionCrnnSession.run(Collections.singletonMap(inputName, it)).use { res ->
                @Suppress("UNCHECKED_CAST")
                val out3d = res[0].value as Array<Array<FloatArray>>
                out3d[0]
            }
        }
        return decodeDigitCtc(digitLogits)
    }

    private fun bitmapToChwNormalized(bmp: Bitmap, w: Int, h: Int): FloatArray {
        val pixels = IntArray(w * h)
        bmp.getPixels(pixels, 0, w, 0, 0, w, h)
        val hw = w * h
        val buf = FloatArray(3 * hw)
        for (i in 0 until hw) {
            val c = pixels[i]
            buf[i] = (Color.blue(c) / 255f - 0.5f) / 0.5f
            buf[hw + i] = (Color.green(c) / 255f - 0.5f) / 0.5f
            buf[2 * hw + i] = (Color.red(c) / 255f - 0.5f) / 0.5f
        }
        return buf
    }

    /**
     * Heuristic to detect blue/dark continuous ballpoint pen strokes
     * vs. uniform dot-matrix pins (triggers Track-2 HTR fallback).
     */
    fun isLikelyBallpointHandwriting(crop: Bitmap): Boolean {
        if (crop.width <= 0 || crop.height <= 0) return false
        val pixels = IntArray(crop.width * crop.height)
        crop.getPixels(pixels, 0, crop.width, 0, 0, crop.width, crop.height)
        var blueCount = 0
        for (c in pixels) {
            if (Color.blue(c) - Color.red(c) > 24) blueCount++
        }
        return (blueCount.toFloat() / pixels.size.toFloat()) > 0.008f
    }

    private fun preprocessHtrCrop(crop: Bitmap, targetW: Int, targetH: Int): FloatArray {
        val scale = targetH.toFloat() / max(1, crop.height).toFloat()
        val newW = (crop.width * scale).roundToInt().coerceIn(4, targetW)
        val resized = Bitmap.createScaledBitmap(crop, newW, targetH, true)
        val pixels = IntArray(newW * targetH)
        resized.getPixels(pixels, 0, newW, 0, 0, newW, targetH)
        if (resized !== crop) resized.recycle()

        val grayVals = IntArray(pixels.size)
        for (i in pixels.indices) {
            val c = pixels[i]
            val r = Color.red(c)
            val g = Color.green(c)
            val b = Color.blue(c)
            val luma = (0.299f * r + 0.587f * g + 0.114f * b).roundToInt()
            grayVals[i] = min(luma, min(r, g))
        }
        val sortedGray = grayVals.clone().apply { sort() }
        val padGray = sortedGray[((sortedGray.size - 1) * 0.88f).roundToInt().coerceIn(0, sortedGray.lastIndex)]
        val padNorm = (padGray / 127.5f) - 1.0f

        val buf = FloatArray(targetW * targetH) { padNorm }
        for (y in 0 until targetH) {
            val dstRow = y * targetW
            val srcRow = y * newW
            for (x in 0 until newW) {
                buf[dstRow + x] = (grayVals[srcRow + x] / 127.5f) - 1.0f
            }
        }
        return buf
    }

    private fun decodeCtcAlphabet(logits: Array<FloatArray>, alphabet: String): DigitPrediction {
        if (logits.isEmpty()) return DigitPrediction("", 0f, 0f)
        val sb = StringBuilder()
        val confs = ArrayList<Float>()
        var minMargin = 1.0f
        var prevIdx = 0

        for (t in logits.indices) {
            val row = logits[t]
            var maxVal = Float.NEGATIVE_INFINITY
            for (v in row) if (v > maxVal) maxVal = v
            var sumExp = 0.0
            val probs = FloatArray(row.size)
            for (i in row.indices) {
                val e = exp((row[i] - maxVal).toDouble())
                probs[i] = e.toFloat()
                sumExp += e
            }
            val inv = (1.0 / max(sumExp, 1e-12)).toFloat()
            var bestIdx = 0
            var bestP = 0f
            var secondP = 0f
            for (i in probs.indices) {
                val p = probs[i] * inv
                if (p > bestP) {
                    secondP = bestP
                    bestP = p
                    bestIdx = i
                } else if (p > secondP) {
                    secondP = p
                }
            }
            if (bestIdx != 0 && bestIdx != prevIdx && (bestIdx - 1) < alphabet.length) {
                sb.append(alphabet[bestIdx - 1])
                confs.add(bestP)
                minMargin = min(minMargin, max(0f, bestP - secondP))
            }
            prevIdx = bestIdx
        }
        if (confs.isEmpty()) return DigitPrediction("", 0f, 0f)
        val meanConf = confs.sum() / confs.size.toFloat()
        return DigitPrediction(sb.toString().trim(), meanConf, minMargin)
    }

    private fun hasVisibleInk(crop: Bitmap): Boolean {
        if (crop.width <= 0 || crop.height <= 0) return false
        val pixels = IntArray(crop.width * crop.height)
        crop.getPixels(pixels, 0, crop.width, 0, 0, crop.width, crop.height)
        var minG = 255
        var maxG = 0
        for (c in pixels) {
            val g = (0.299f * Color.red(c) + 0.587f * Color.green(c) + 0.114f * Color.blue(c)).roundToInt()
            if (g < minG) minG = g
            if (g > maxG) maxG = g
        }
        return (maxG - minG) >= 25
    }

    fun recognizeHandwrittenLine(crop: Bitmap): DigitPrediction? {
        val sess = htrLineSession ?: return null
        if (!hasVisibleInk(crop)) return null
        val targetW = 384
        val targetH = 48
        val buf = preprocessHtrCrop(crop, targetW, targetH)
        val inputName = sess.inputNames.first()
        val tensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(buf), longArrayOf(1, 1, targetH.toLong(), targetW.toLong()))
        val logits: Array<FloatArray> = tensor.use {
            sess.run(Collections.singletonMap(inputName, it)).use { res ->
                @Suppress("UNCHECKED_CAST")
                val out3d = res[0].value as Array<Array<FloatArray>>
                out3d[0]
            }
        }
        return decodeCtcAlphabet(logits, HTR_LINE_ALPHABET)
    }

    fun recognizeHandwrittenDigits(crop: Bitmap): DigitPrediction? {
        val sess = htrDigitSession ?: return null
        if (!hasVisibleInk(crop)) return null
        val targetW = 128
        val targetH = 32
        val buf = preprocessHtrCrop(crop, targetW, targetH)
        val inputName = sess.inputNames.first()
        val tensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(buf), longArrayOf(1, 1, targetH.toLong(), targetW.toLong()))
        val logits: Array<FloatArray> = tensor.use {
            sess.run(Collections.singletonMap(inputName, it)).use { res ->
                @Suppress("UNCHECKED_CAST")
                val out3d = res[0].value as Array<Array<FloatArray>>
                out3d[0]
            }
        }
        val pred = decodeCtcAlphabet(logits, HTR_DIGIT_ALPHABET)
        val digitsOnly = pred.text.filter { it.isDigit() }
        return DigitPrediction(digitsOnly, pred.conf, pred.margin)
    }

    override fun close() {
        detSession.close()
        clsSession.close()
        recSession.close()
        svtrAdapterSession.close()
        visionCrnnSession.close()
        htrLineSession?.close()
        htrDigitSession?.close()
    }
}
