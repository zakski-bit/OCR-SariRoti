package id.qualita.bacaretur4t

import android.graphics.Bitmap
import android.hardware.usb.UsbDevice
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.util.Log
import android.view.PixelCopy
import android.view.Surface
import android.view.SurfaceHolder
import android.view.SurfaceView
import com.herohan.uvcapp.CameraException
import com.herohan.uvcapp.CameraHelper
import com.herohan.uvcapp.ICameraHelper
import com.serenegiant.usb.Size
import com.serenegiant.usb.UVCCamera
import java.io.ByteArrayOutputStream
import java.io.OutputStream
import java.net.InetAddress
import java.net.ServerSocket
import java.net.Socket
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

/**
 * Localhost HTTP MJPEG + JPEG snapshot server backed by UVCAndroid CameraHelper.
 * Uses a real Window-backed SurfaceView behind the WebView and PixelCopy so
 * UVCAndroid's OpenGL renderer stays active and streams live frames into the
 * WebView's existing <img> modal.
 */
class UsbUvcStreamServer(
    private val targetVendorId: Int,
    private val targetProductId: Int,
    private val surfaceView: SurfaceView
) {
    companion object {
        private const val TAG = "UsbUvcStreamServer"
        private const val BOUNDARY = "uvcframe"
    }

    private val running = AtomicBoolean(false)
    private val frameLock = Object()
    private val frameSeq = AtomicLong(0L)
    @Volatile private var latestJpeg: ByteArray? = null
    @Volatile private var previewWidth = 1280
    @Volatile private var previewHeight = 720
    @Volatile private var lastError: String? = null

    private var serverSocket: ServerSocket? = null
    private val httpPool = Executors.newCachedThreadPool()
    private val mainHandler = Handler(Looper.getMainLooper())

    private var cameraHelper: ICameraHelper? = null
    private var attachedSurface: Surface? = null
    private var holderCallback: SurfaceHolder.Callback? = null
    private var copyThread: HandlerThread? = null
    private var copyHandler: Handler? = null
    private var copyBitmap: Bitmap? = null
    private val copyAttempts = AtomicLong(0L)

    val port: Int
        get() = serverSocket?.localPort ?: -1

    fun start(): Int {
        if (running.getAndSet(true)) return port
        val ss = ServerSocket(0, 16, InetAddress.getByName("127.0.0.1"))
        serverSocket = ss

        httpPool.execute {
            while (running.get()) {
                try {
                    val client = ss.accept()
                    httpPool.execute { handleClient(client) }
                } catch (_: Exception) {
                    if (!running.get()) break
                }
            }
        }

        mainHandler.post { initUvcCamera() }
        return ss.localPort
    }

    private fun isMatchingDevice(device: UsbDevice): Boolean {
        return (targetVendorId < 0 || device.vendorId == targetVendorId) &&
            (targetProductId < 0 || device.productId == targetProductId)
    }

    private fun pickBestSize(sizes: List<Size>?): Size? {
        if (sizes.isNullOrEmpty()) return null
        val mjpeg = sizes.filter { it.type == UVCCamera.UVC_VS_FRAME_MJPEG || it.type == UVCCamera.FRAME_FORMAT_MJPEG }
        val pool = if (mjpeg.isNotEmpty()) mjpeg else sizes
        return pool.firstOrNull { it.width == 1280 && it.height == 720 }
            ?: pool.firstOrNull { it.width == 1920 && it.height == 1080 }
            ?: pool.firstOrNull { it.width == 640 && it.height == 480 }
            ?: pool.firstOrNull()
    }

    private fun initUvcCamera() {
        if (!running.get()) return
        try {
            val helper = CameraHelper()
            cameraHelper = helper
            helper.setStateCallback(object : ICameraHelper.StateCallback {
                override fun onAttach(device: UsbDevice?) {
                    Log.i(TAG, "onAttach: ${device?.productName} vid=${device?.vendorId} pid=${device?.productId}")
                    if (device != null && isMatchingDevice(device)) {
                        helper.selectDevice(device)
                    }
                }

                override fun onDeviceOpen(device: UsbDevice?, isFirstOpen: Boolean) {
                    Log.i(TAG, "onDeviceOpen: ${device?.productName} isFirstOpen=$isFirstOpen")
                    if (!running.get()) return
                    val sizes = helper.supportedSizeList
                    Log.i(TAG, "supportedSizeList count=${sizes?.size ?: -1}")
                    sizes?.forEachIndexed { idx, s ->
                        if (idx < 25) {
                            Log.i(TAG, "  size[$idx]: ${s.width}x${s.height} type=${s.type} fps=${s.fps}")
                        }
                    }
                    // Prefer uncompressed YUYV (type 4 / 0) at 640x480 or 1280x720 first to bypass MJPEG decoder issues,
                    // otherwise pick 1280x720 or 640x480 MJPEG.
                    val yuyv = sizes?.filter { it.type == 4 || it.type == 0 } ?: emptyList()
                    val chosen = yuyv.firstOrNull { it.width == 1280 && it.height == 720 }
                        ?: yuyv.firstOrNull { it.width == 640 && it.height == 480 }
                        ?: sizes?.firstOrNull { it.width == 1280 && it.height == 720 }
                        ?: sizes?.firstOrNull { it.width == 640 && it.height == 480 }
                        ?: pickBestSize(sizes)
                    if (chosen != null) {
                        previewWidth = chosen.width
                        previewHeight = chosen.height
                        Log.i(TAG, "Opening camera with chosen size: ${chosen.width}x${chosen.height} type=${chosen.type}")
                        try {
                            helper.openCamera(chosen)
                        } catch (e: Exception) {
                            Log.w(TAG, "openCamera(Size) failed, falling back to openCamera(): ${e.message}")
                            helper.openCamera()
                        }
                    } else {
                        helper.openCamera()
                    }
                }

                override fun onCameraOpen(device: UsbDevice?) {
                    Log.i(TAG, "onCameraOpen: ${device?.productName}")
                    if (!running.get()) return

                    val cur = helper.previewSize
                    if (cur != null && cur.width > 0 && cur.height > 0) {
                        previewWidth = cur.width
                        previewHeight = cur.height
                    }
                    Log.i(TAG, "Active preview size: ${previewWidth}x${previewHeight}")
                    val sizesInOpen = helper.supportedSizeList
                    Log.i(TAG, "onCameraOpen supportedSizeList count=${sizesInOpen?.size ?: -1}")
                    sizesInOpen?.forEachIndexed { idx, s ->
                        if (idx < 20) {
                            Log.i(TAG, "  openSize[$idx]: ${s.width}x${s.height} type=${s.type} fps=${s.fps} fpsList=${s.fpsList}")
                        }
                    }
                    // Prefer 1280x720 MJPEG (type=7) with sane fps (<=30) from fpsList
                    val mjpeg720 = sizesInOpen?.firstOrNull { it.type == 7 && it.width == 1280 && it.height == 720 }
                    val preferred = if (mjpeg720 != null) {
                        val validFps = mjpeg720.fpsList?.firstOrNull { it in 15..30 }
                            ?: mjpeg720.fpsList?.minOrNull()
                            ?: 30
                        Size(mjpeg720.type, mjpeg720.width, mjpeg720.height, validFps, mjpeg720.fpsList)
                    } else {
                        sizesInOpen?.firstOrNull { it.width == 640 && it.height == 360 }
                    }
                    if (preferred != null) {
                        try {
                            Log.i(TAG, "Applying setPreviewSize: ${preferred.width}x${preferred.height} type=${preferred.type} fps=${preferred.fps}")
                            helper.setPreviewSize(preferred)
                            previewWidth = preferred.width
                            previewHeight = preferred.height
                        } catch (e: Exception) {
                            Log.w(TAG, "setPreviewSize failed: ${e.message}")
                        }
                    }

                    val startCopyLoop = {
                        if (copyThread == null && running.get()) {
                            val ht = HandlerThread("UvcPixelCopy").apply { start() }
                            val ch = Handler(ht.looper)
                            copyThread = ht
                            copyHandler = ch
                            val capW = previewWidth.coerceIn(320, 960)
                            val capH = previewHeight.coerceIn(180, 540)
                            copyBitmap = Bitmap.createBitmap(capW, capH, Bitmap.Config.ARGB_8888)

                            lateinit var pollTask: Runnable
                            pollTask = Runnable {
                                if (!running.get()) return@Runnable
                                val surf = attachedSurface
                                val bmp = copyBitmap
                                if (surf != null && surf.isValid && bmp != null) {
                                    try {
                                        PixelCopy.request(surfaceView, bmp, { copyResult ->
                                            if (!running.get()) return@request
                                            if (copyResult == PixelCopy.SUCCESS) {
                                                try {
                                                    val baos = ByteArrayOutputStream()
                                                    bmp.compress(Bitmap.CompressFormat.JPEG, 82, baos)
                                                    val jpg = baos.toByteArray()
                                                    if (jpg.isNotEmpty()) {
                                                        synchronized(frameLock) {
                                                            latestJpeg = jpg
                                                            val count = frameSeq.incrementAndGet()
                                                            frameLock.notifyAll()
                                                            if (count == 1L || count % 60L == 0L) {
                                                                Log.i(TAG, "PixelCopy frame #$count: bytes=${jpg.size} (${capW}x${capH})")
                                                            }
                                                        }
                                                    }
                                                } catch (e: Exception) {
                                                    Log.w(TAG, "PixelCopy JPEG encode error: ${e.message}")
                                                }
                                            } else {
                                                val att = copyAttempts.incrementAndGet()
                                                if (att == 1L || att % 20L == 0L) {
                                                    Log.w(TAG, "PixelCopy attempt #$att result=$copyResult view=${surfaceView.width}x${surfaceView.height}")
                                                }
                                            }
                                            if (running.get()) {
                                                ch.postDelayed(pollTask, 45L)
                                            }
                                        }, ch)
                                        return@Runnable
                                    } catch (e: Exception) {
                                        val att = copyAttempts.incrementAndGet()
                                        if (att == 1L || att % 20L == 0L) {
                                            Log.w(TAG, "PixelCopy request error #$att: ${e.message}")
                                        }
                                    }
                                }
                                if (running.get()) {
                                    ch.postDelayed(pollTask, 80L)
                                }
                            }
                            ch.postDelayed(pollTask, 120L)
                        }
                    }

                    val attachAndStart = { surf: Surface ->
                        if (running.get() && surf.isValid) {
                            attachedSurface = surf
                            try {
                                helper.addSurface(surf, false)
                                Log.i(TAG, "Attached SurfaceView Surface to CameraHelper")
                            } catch (e: Exception) {
                                Log.w(TAG, "Failed attaching SurfaceView surface: ${e.message}")
                            }
                            helper.startPreview()
                            startCopyLoop()
                        }
                    }

                    val cb = object : SurfaceHolder.Callback {
                        override fun surfaceCreated(holder: SurfaceHolder) {
                            attachAndStart(holder.surface)
                        }
                        override fun surfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) {}
                        override fun surfaceDestroyed(holder: SurfaceHolder) {
                            attachedSurface?.let {
                                try { helper.removeSurface(it) } catch (_: Exception) {}
                            }
                            attachedSurface = null
                        }
                    }
                    holderCallback = cb
                    surfaceView.holder.addCallback(cb)

                    val curSurf = surfaceView.holder.surface
                    if (curSurf != null && curSurf.isValid) {
                        attachAndStart(curSurf)
                    } else {
                        Log.i(TAG, "Waiting for SurfaceView surfaceCreated...")
                    }
                }

                override fun onCameraClose(device: UsbDevice?) {}
                override fun onDeviceClose(device: UsbDevice?) {}

                override fun onDetach(device: UsbDevice?) {
                    lastError = "Kamera USB dilepas"
                    helper.closeCamera()
                }

                override fun onCancel(device: UsbDevice?) {
                    lastError = "Izin USB dibatalkan"
                }

                override fun onError(device: UsbDevice?, e: CameraException?) {
                    lastError = e?.message ?: "Error UVC"
                    Log.e(TAG, "UVC error: $lastError")
                }
            })

            val attached = helper.deviceList
            val target = if (targetVendorId >= 0) {
                attached?.firstOrNull { isMatchingDevice(it) }
            } else {
                attached?.firstOrNull()
            }
            if (target != null) {
                Log.i(TAG, "Selecting attached USB UVC: ${target.productName} (${target.vendorId}:${target.productId})")
                helper.selectDevice(target)
            } else {
                lastError = "Kamera USB tidak ditemukan"
                Log.w(TAG, "No matching attached USB UVC device for vid=$targetVendorId pid=$targetProductId")
            }
        } catch (e: Exception) {
            lastError = e.message ?: "Gagal init UVC"
            Log.e(TAG, "initUvcCamera failed", e)
        }
    }

    private fun handleClient(socket: Socket) {
        socket.use { sock ->
            try {
                val input = sock.getInputStream().bufferedReader()
                val reqLine = input.readLine() ?: return
                val path = reqLine.split(" ").getOrNull(1)?.substringBefore("?") ?: "/"
                while (true) {
                    val line = input.readLine() ?: break
                    if (line.isEmpty()) break
                }

                val out = sock.getOutputStream()
                when (path) {
                    "/mjpeg" -> writeMjpegStream(out)
                    "/snap.jpg" -> writeSnapshot(out)
                    else -> writeStatus(out)
                }
            } catch (_: Exception) {
                // Client disconnected
            }
        }
    }

    private fun writeMjpegStream(out: OutputStream) {
        val header = (
            "HTTP/1.1 200 OK\r\n" +
                "Cache-Control: no-store, no-cache, must-revalidate\r\n" +
                "Pragma: no-cache\r\n" +
                "Access-Control-Allow-Origin: *\r\n" +
                "Connection: close\r\n" +
                "Content-Type: multipart/x-mixed-replace; boundary=$BOUNDARY\r\n\r\n"
            ).toByteArray(Charsets.US_ASCII)
        out.write(header)
        out.flush()

        var sentSeq = -1L
        while (running.get()) {
            var jpg: ByteArray? = null
            synchronized(frameLock) {
                while (running.get() && (latestJpeg == null || frameSeq.get() == sentSeq)) {
                    frameLock.wait(250L)
                }
                if (!running.get()) return
                jpg = latestJpeg
                sentSeq = frameSeq.get()
            }
            val bytes = jpg ?: continue
            val partHeader = (
                "--$BOUNDARY\r\n" +
                    "Content-Type: image/jpeg\r\n" +
                    "Content-Length: ${bytes.size}\r\n\r\n"
                ).toByteArray(Charsets.US_ASCII)
            out.write(partHeader)
            out.write(bytes)
            out.write("\r\n".toByteArray(Charsets.US_ASCII))
            out.flush()
        }
    }

    private fun writeSnapshot(out: OutputStream) {
        val bytes = latestJpeg
        if (bytes == null) {
            val resp = "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\n\r\n"
            out.write(resp.toByteArray(Charsets.US_ASCII))
            out.flush()
            return
        }
        val header = (
            "HTTP/1.1 200 OK\r\n" +
                "Content-Type: image/jpeg\r\n" +
                "Access-Control-Allow-Origin: *\r\n" +
                "Connection: close\r\n" +
                "Content-Length: ${bytes.size}\r\n\r\n"
            ).toByteArray(Charsets.US_ASCII)
        out.write(header)
        out.write(bytes)
        out.flush()
    }

    private fun writeStatus(out: OutputStream) {
        val body = """{"ready":${latestJpeg != null},"width":$previewWidth,"height":$previewHeight,"frames":${frameSeq.get()},"error":${if (lastError == null) "null" else "\"$lastError\""}}"""
        val bodyBytes = body.toByteArray(Charsets.UTF_8)
        val header = (
            "HTTP/1.1 200 OK\r\n" +
                "Content-Type: application/json\r\n" +
                "Access-Control-Allow-Origin: *\r\n" +
                "Connection: close\r\n" +
                "Content-Length: ${bodyBytes.size}\r\n\r\n"
            ).toByteArray(Charsets.US_ASCII)
        out.write(header)
        out.write(bodyBytes)
        out.flush()
    }

    fun stop() {
        if (!running.getAndSet(false)) return
        synchronized(frameLock) { frameLock.notifyAll() }
        try { serverSocket?.close() } catch (_: Exception) {}
        serverSocket = null
        try { copyHandler?.removeCallbacksAndMessages(null) } catch (_: Exception) {}
        try { copyThread?.quitSafely() } catch (_: Exception) {}
        copyThread = null
        copyHandler = null
        mainHandler.post {
            try { holderCallback?.let { surfaceView.holder.removeCallback(it) } } catch (_: Exception) {}
            holderCallback = null
            try { attachedSurface?.let { cameraHelper?.removeSurface(it) } } catch (_: Exception) {}
            attachedSurface = null
            try { cameraHelper?.stopPreview() } catch (_: Exception) {}
            try { cameraHelper?.closeCamera() } catch (_: Exception) {}
            try { cameraHelper?.releaseAll() } catch (_: Exception) {}
            cameraHelper = null
            try { copyBitmap?.recycle() } catch (_: Exception) {}
            copyBitmap = null
        }
    }
}
