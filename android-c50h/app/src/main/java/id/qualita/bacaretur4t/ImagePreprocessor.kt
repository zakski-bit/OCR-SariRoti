package id.qualita.bacaretur4t

import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.Matrix
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt

object ImagePreprocessor {

    fun limitMaxDimension(src: Bitmap, maxDim: Int = 1600): Bitmap {
        val w = src.width
        val h = src.height
        val longest = max(w, h)
        if (longest <= maxDim) return src
        val scale = maxDim.toFloat() / longest.toFloat()
        val nw = max(1, (w * scale).roundToInt())
        val nh = max(1, (h * scale).roundToInt())
        return Bitmap.createScaledBitmap(src, nw, nh, true)
    }

    fun rotateBitmap(src: Bitmap, angleDeg: Float): Bitmap {
        if (abs(angleDeg) < 0.4f) return src
        val m = Matrix()
        m.postRotate(angleDeg)
        return Bitmap.createBitmap(src, 0, 0, src.width, src.height, m, true)
    }

    /**
     * Estimates text skew angle in [-18, +18] degrees using horizontal projection variance
     * on the central 70% region (safe even when outer paper edges are straight).
     */
    fun estimateSkewAngle(src: Bitmap): Float {
        val targetW = 420
        val scale = targetW.toFloat() / max(1, src.width).toFloat()
        val targetH = max(60, (src.height * scale).roundToInt())
        val small = Bitmap.createScaledBitmap(src, targetW, targetH, true)

        val x1 = (targetW * 0.15f).roundToInt()
        val x2 = (targetW * 0.85f).roundToInt()
        val y1 = (targetH * 0.18f).roundToInt()
        val y2 = (targetH * 0.85f).roundToInt()
        val cw = max(10, x2 - x1)
        val ch = max(10, y2 - y1)

        val pixels = IntArray(cw * ch)
        small.getPixels(pixels, 0, cw, x1, y1, cw, ch)
        val dark = FloatArray(cw * ch)
        for (i in pixels.indices) {
            val c = pixels[i]
            val luma = 0.299f * Color.red(c) + 0.587f * Color.green(c) + 0.114f * Color.blue(c)
            dark[i] = (255f - luma).coerceAtLeast(0f)
        }

        fun scoreAngle(deg: Float): Double {
            val rad = Math.toRadians(deg.toDouble())
            val tanA = kotlin.math.tan(rad)
            val bins = DoubleArray(ch)
            val cx = cw * 0.5
            for (y in 0 until ch) {
                for (x in 0 until cw step 2) {
                    val v = dark[y * cw + x]
                    if (v < 35f) continue
                    val ny = (y - (x - cx) * tanA).roundToInt()
                    if (ny in 0 until ch) bins[ny] += v
                }
            }
            var sumSq = 0.0
            for (b in bins) sumSq += b * b
            return sumSq
        }

        var bestAngle = 0f
        var bestScore = scoreAngle(0f)
        var deg = -18f
        while (deg <= 18f) {
            val s = scoreAngle(deg)
            if (s > bestScore) {
                bestScore = s
                bestAngle = deg
            }
            deg += 1.5f
        }

        var fine = bestAngle - 1.5f
        while (fine <= bestAngle + 1.5f) {
            val s = scoreAngle(fine)
            if (s > bestScore) {
                bestScore = s
                bestAngle = fine
            }
            fine += 0.5f
        }
        if (small !== src) small.recycle()
        return if (abs(bestAngle) >= 1.2f) bestAngle else 0f
    }

    /**
     * Separable 2D morphological dilation (local maximum) on a downsampled grayscale grid
     * so dark dot-matrix text is excluded from paper background estimation.
     */
    private fun estimatePaperBackground(gray: IntArray, w: Int, h: Int): FloatArray {
        val ds = 8
        val bw = max(12, w / ds)
        val bh = max(12, h / ds)
        val blockMax = FloatArray(bw * bh)

        // Take bright 90th-like max per 8x8 cell (true paper reflectance, never text ink)
        for (by in 0 until bh) {
            val yStart = by * ds
            val yEnd = min(h, yStart + ds)
            for (bx in 0 until bw) {
                val xStart = bx * ds
                val xEnd = min(w, xStart + ds)
                var maxV = 0
                for (y in yStart until yEnd) {
                    val rowOff = y * w
                    for (x in xStart until xEnd) {
                        val v = gray[rowOff + x]
                        if (v > maxV) maxV = v
                    }
                }
                blockMax[by * bw + bx] = maxV.toFloat()
            }
        }

        // Separable max-filter radius=2 (covers ~40px window on full image) to bridge dense text lines
        val r = 2
        val tmpMax = FloatArray(bw * bh)
        for (y in 0 until bh) {
            val off = y * bw
            for (x in 0 until bw) {
                var m = 0f
                for (dx in -r..r) {
                    val nx = (x + dx).coerceIn(0, bw - 1)
                    val v = blockMax[off + nx]
                    if (v > m) m = v
                }
                tmpMax[off + x] = m
            }
        }
        val morphMax = FloatArray(bw * bh)
        for (y in 0 until bh) {
            for (x in 0 until bw) {
                var m = 0f
                for (dy in -r..r) {
                    val ny = (y + dy).coerceIn(0, bh - 1)
                    val v = tmpMax[ny * bw + x]
                    if (v > m) m = v
                }
                morphMax[y * bw + x] = m
            }
        }

        // Smooth box blur radius=2 on background grid to eliminate blockiness
        val smoothH = FloatArray(bw * bh)
        for (y in 0 until bh) {
            val off = y * bw
            for (x in 0 until bw) {
                var sum = 0f
                var cnt = 0
                for (dx in -2..2) {
                    val nx = (x + dx).coerceIn(0, bw - 1)
                    sum += morphMax[off + nx]
                    cnt++
                }
                smoothH[off + x] = sum / cnt
            }
        }
        val bgGrid = FloatArray(bw * bh)
        for (y in 0 until bh) {
            for (x in 0 until bw) {
                var sum = 0f
                var cnt = 0
                for (dy in -2..2) {
                    val ny = (y + dy).coerceIn(0, bh - 1)
                    sum += smoothH[ny * bw + x]
                    cnt++
                }
                bgGrid[y * bw + x] = max(48f, sum / cnt)
            }
        }

        // Bilinear upscale back to (w, h)
        val bgFull = FloatArray(w * h)
        val scaleX = (bw - 1).toFloat() / max(1, w - 1).toFloat()
        val scaleY = (bh - 1).toFloat() / max(1, h - 1).toFloat()
        for (y in 0 until h) {
            val gy = y * scaleY
            val y0 = gy.toInt().coerceIn(0, bh - 1)
            val y1 = min(bh - 1, y0 + 1)
            val fy = gy - y0
            val rowOut = y * w
            val r0 = y0 * bw
            val r1 = y1 * bw
            for (x in 0 until w) {
                val gx = x * scaleX
                val x0 = gx.toInt().coerceIn(0, bw - 1)
                val x1 = min(bw - 1, x0 + 1)
                val fx = gx - x0
                val v00 = bgGrid[r0 + x0]
                val v10 = bgGrid[r0 + x1]
                val v01 = bgGrid[r1 + x0]
                val v11 = bgGrid[r1 + x1]
                val top = v00 + (v10 - v00) * fx
                val bot = v01 + (v11 - v01) * fx
                bgFull[rowOut + x] = max(48f, top + (bot - top) * fy)
            }
        }
        return bgFull
    }

    /**
     * Ink-safe CamScanner-style illumination flattening + gentle dot-matrix contrast polish.
     * Uses morphological local-max background estimation so faint 9-pin dot-matrix text
     * is NEVER erased into white background.
     */
    fun camScannerBw(src: Bitmap): Bitmap {
        val w = src.width
        val h = src.height
        val pixels = IntArray(w * h)
        src.getPixels(pixels, 0, w, 0, 0, w, h)

        val gray = IntArray(w * h)
        for (i in pixels.indices) {
            val c = pixels[i]
            gray[i] = (0.299f * Color.red(c) + 0.587f * Color.green(c) + 0.114f * Color.blue(c)).roundToInt()
        }

        val bgFull = estimatePaperBackground(gray, w, h)
        val outPixels = IntArray(w * h)
        for (i in pixels.indices) {
            // Divide by true white-paper background (NOT text-averaged downscale)
            val norm = ((gray[i].toFloat() / bgFull[i]) * 252f).coerceIn(0f, 255f)
            // Preserve faint dot-matrix strokes: only pure paper (>= 242) snaps to white (255)
            val v = when {
                norm >= 242f -> 255
                norm <= 110f -> ((norm / 110f) * 24f).roundToInt().coerceIn(0, 24)
                else -> {
                    val t = (norm - 110f) / (242f - 110f) // 0..1
                    val curved = t.toDouble().pow(1.65).toFloat() // gently darkens faint 9-pin ink
                    (24f + curved * 231f).roundToInt().coerceIn(24, 255)
                }
            }
            outPixels[i] = Color.rgb(v, v, v)
        }

        val out = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        out.setPixels(outPixels, 0, w, 0, 0, w, h)
        return out
    }

    fun cropSafe(src: Bitmap, ymin: Int, xmin: Int, ymax: Int, xmax: Int): Bitmap {
        val x1 = xmin.coerceIn(0, max(0, src.width - 1))
        val y1 = ymin.coerceIn(0, max(0, src.height - 1))
        val x2 = xmax.coerceIn(x1 + 1, src.width)
        val y2 = ymax.coerceIn(y1 + 1, src.height)
        return Bitmap.createBitmap(src, x1, y1, x2 - x1, y2 - y1)
    }
}
