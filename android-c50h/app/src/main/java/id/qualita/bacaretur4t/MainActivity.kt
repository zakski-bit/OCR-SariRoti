package id.qualita.bacaretur4t

import android.Manifest
import android.annotation.SuppressLint
import android.app.Activity
import android.content.Context
import android.content.Intent
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.hardware.usb.UsbConstants
import android.hardware.usb.UsbManager
import org.json.JSONArray
import org.json.JSONObject
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import java.io.ByteArrayOutputStream
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.print.PrintAttributes
import android.print.PrintManager
import android.provider.MediaStore
import android.util.Base64
import android.webkit.JavascriptInterface
import android.webkit.PermissionRequest
import android.webkit.ValueCallback
import android.webkit.WebChromeClient
import android.webkit.WebResourceRequest
import android.webkit.WebResourceResponse
import android.webkit.WebView
import android.webkit.WebViewClient
import android.view.SurfaceView
import android.widget.FrameLayout
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import androidx.webkit.WebViewAssetLoader
import java.io.File
import java.util.concurrent.ConcurrentHashMap

class MainActivity : AppCompatActivity() {

    private lateinit var webView: WebView
    private lateinit var uvcSurfaceView: SurfaceView
    private lateinit var bridge: OfflineApiBridge
    private val pendingBodies = ConcurrentHashMap<String, ByteArray>()
    private var fileChooserCallback: ValueCallback<Array<Uri>>? = null
    private var cameraPhotoFile: File? = null
    private var uvcStreamServer: UsbUvcStreamServer? = null

    private val permLauncher = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) { /* Permissions handled gracefully */ }

    private val filePickerLauncher = registerForActivityResult(
        ActivityResultContracts.StartActivityForResult()
    ) { result ->
        val cb = fileChooserCallback
        fileChooserCallback = null
        if (cb == null) return@registerForActivityResult
        if (result.resultCode == Activity.RESULT_OK) {
            val uris = result.data?.data?.let { arrayOf(it) }
                ?: cameraPhotoFile?.takeIf { it.exists() && it.length() > 0 }?.let {
                    arrayOf(FileProvider.getUriForFile(this, "${packageName}.fileprovider", it))
                }
            cb.onReceiveValue(uris)
        } else {
            cb.onReceiveValue(null)
        }
    }

    private val nativeCameraLauncher = registerForActivityResult(
        ActivityResultContracts.StartActivityForResult()
    ) { result ->
        if (result.resultCode == Activity.RESULT_OK) {
            val file = cameraPhotoFile
            if (file != null && file.exists() && file.length() > 0) {
                Thread {
                    try {
                        val rawBmp = BitmapFactory.decodeFile(file.absolutePath)
                        val bytes = if (rawBmp != null) {
                            val scaled = ImagePreprocessor.limitMaxDimension(rawBmp, 1600)
                            if (scaled !== rawBmp) rawBmp.recycle()
                            val baos = ByteArrayOutputStream()
                            scaled.compress(Bitmap.CompressFormat.JPEG, 88, baos)
                            scaled.recycle()
                            baos.toByteArray()
                        } else {
                            file.readBytes()
                        }
                        val b64 = Base64.encodeToString(bytes, Base64.NO_WRAP)
                        val dataUrl = "data:image/jpeg;base64,$b64"
                        webView.post {
                            webView.evaluateJavascript(
                                "window.__onNativeScanDataUrl && window.__onNativeScanDataUrl('$dataUrl', '${file.name}')",
                                null
                            )
                        }
                    } catch (_: Exception) {
                        // Ignore decode errors gracefully
                    }
                }.start()
            }
        }
    }

    @SuppressLint("SetJavaScriptEnabled")
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        requestRuntimePermissions()

        val db = ReturDatabaseHelper(this)
        val catalogJson = assets.open("catalog_seed.json").bufferedReader().use { it.readText() }
        val catalog = CatalogMatcher.fromJsonString(catalogJson)
        val ocrLazy = lazy { OnnxOcrEngine(assets) }

        bridge = OfflineApiBridge(this, db, catalog, ocrLazy) { xlsxFile ->
            runOnUiThread { shareOrNotifyExport(xlsxFile) }
        }

        val rootContainer = FrameLayout(this)
        uvcSurfaceView = SurfaceView(this)
        webView = WebView(this)
        rootContainer.addView(
            uvcSurfaceView,
            FrameLayout.LayoutParams(960, 540)
        )
        rootContainer.addView(
            webView,
            FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT,
                FrameLayout.LayoutParams.MATCH_PARENT
            )
        )
        setContentView(rootContainer)

        val assetLoader = WebViewAssetLoader.Builder()
            .addPathHandler("/", WebViewAssetLoader.AssetsPathHandler(this))
            .build()

        webView.settings.apply {
            javaScriptEnabled = true
            domStorageEnabled = true
            allowFileAccess = true
            mediaPlaybackRequiresUserGesture = false
            mixedContentMode = android.webkit.WebSettings.MIXED_CONTENT_ALWAYS_ALLOW
        }

        webView.addJavascriptInterface(RequestBodyBridge(), "AndroidRequestCache")
        webView.addJavascriptInterface(TelpoDeviceBridge(), "TelpoDevice")
        webView.addJavascriptInterface(AndroidPrintBridge(), "AndroidPrint")

        webView.webChromeClient = object : WebChromeClient() {
            override fun onConsoleMessage(consoleMessage: android.webkit.ConsoleMessage?): Boolean {
                android.util.Log.d(
                    "WebViewConsole",
                    "${consoleMessage?.messageLevel()} ${consoleMessage?.message()} (${consoleMessage?.sourceId()}:${consoleMessage?.lineNumber()})"
                )
                return true
            }

            override fun onPermissionRequest(request: PermissionRequest?) {
                runOnUiThread { request?.grant(request.resources) }
            }

            override fun onShowFileChooser(
                vw: WebView?,
                filePathCallback: ValueCallback<Array<Uri>>?,
                fileChooserParams: FileChooserParams?
            ): Boolean {
                fileChooserCallback?.onReceiveValue(null)
                fileChooserCallback = filePathCallback
                val photo = File(cacheDir, "pick_${System.currentTimeMillis()}.jpg")
                cameraPhotoFile = photo
                val photoUri = FileProvider.getUriForFile(this@MainActivity, "${packageName}.fileprovider", photo)

                val camIntent = Intent(MediaStore.ACTION_IMAGE_CAPTURE).apply {
                    putExtra(MediaStore.EXTRA_OUTPUT, photoUri)
                }
                val galleryIntent = Intent(Intent.ACTION_GET_CONTENT).apply {
                    addCategory(Intent.CATEGORY_OPENABLE)
                    type = "image/*"
                }
                val chooser = Intent.createChooser(galleryIntent, "Pilih / Foto Surat Retur").apply {
                    putExtra(Intent.EXTRA_INITIAL_INTENTS, arrayOf(camIntent))
                }
                filePickerLauncher.launch(chooser)
                return true
            }
        }

        webView.webViewClient = object : WebViewClient() {
            override fun shouldInterceptRequest(view: WebView?, request: WebResourceRequest): WebResourceResponse? {
                val url = request.url.toString()
                val reqKey = request.requestHeaders["X-Offline-Body-Key"]
                val body = if (reqKey != null) pendingBodies.remove(reqKey) else null

                bridge.handleRequest(request, body)?.let { return it }

                if (url.startsWith("https://appassets.androidplatform.net/")) {
                    val mapped = url.replace("https://appassets.androidplatform.net/", "https://appassets.androidplatform.net/web/")
                    return assetLoader.shouldInterceptRequest(Uri.parse(mapped))
                }
                return super.shouldInterceptRequest(view, request)
            }

            override fun onPageFinished(view: WebView?, url: String?) {
                super.onPageFinished(view, url)
                // Inject light fetch-body shim so POST/PUT/multipart payloads reach Kotlin shouldInterceptRequest reliably
                view?.evaluateJavascript(
                    """
                    (function(){
                      if (window.__offlineFetchWrapped) return;
                      window.__offlineFetchWrapped = true;
                      var origFetch = window.fetch.bind(window);
                      window.fetch = async function(input, init) {
                        if (init && init.body) {
                          var key = 'b_' + Date.now() + '_' + Math.random().toString(36).slice(2);
                          if (init.body instanceof FormData) {
                            var file = init.body.get('file');
                            if (file) {
                              var b64 = await new Promise(function(resolve, reject) {
                                var fr = new FileReader();
                                fr.onload = function() {
                                  var res = String(fr.result || '');
                                  var idx = res.indexOf(',');
                                  resolve(idx >= 0 ? res.slice(idx + 1) : res);
                                };
                                fr.onerror = reject;
                                fr.readAsDataURL(file);
                              });
                              window.AndroidRequestCache.storeRaw(key, b64);
                            }
                            var rois = init.body.get('scan_rois');
                            if (rois) {
                              init.headers = Object.assign({}, init.headers || {}, { 'X-Offline-Scan-Rois': String(rois) });
                            }
                          } else if (typeof init.body === 'string') {
                            window.AndroidRequestCache.storeText(key, init.body);
                          }
                          init.headers = Object.assign({}, init.headers || {}, { 'X-Offline-Body-Key': key });
                        }
                        return origFetch(input, init);
                      };
                    })();
                    """.trimIndent(),
                    null
                )
            }
        }

        webView.loadUrl("https://appassets.androidplatform.net/index.html")
    }

    private fun shareOrNotifyExport(xlsxFile: File) {
        try {
            val dlDir = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS)
            if (dlDir != null && (dlDir.exists() || dlDir.mkdirs())) {
                val dest = File(dlDir, xlsxFile.name)
                xlsxFile.copyTo(dest, overwrite = true)
            }
            val uri = FileProvider.getUriForFile(this, "${packageName}.fileprovider", xlsxFile)
            val shareIntent = Intent(Intent.ACTION_SEND).apply {
                type = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                putExtra(Intent.EXTRA_STREAM, uri)
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
            startActivity(Intent.createChooser(shareIntent, "Simpan / Bagikan Excel"))
        } catch (e: Exception) {
            Toast.makeText(this, "Excel tersimpan: ${xlsxFile.name}", Toast.LENGTH_LONG).show()
        }
    }

    private fun requestRuntimePermissions() {
        val perms = mutableListOf(Manifest.permission.CAMERA)
        if (Build.VERSION.SDK_INT >= 33) {
            perms.add(Manifest.permission.READ_MEDIA_IMAGES)
        } else {
            perms.add(Manifest.permission.READ_EXTERNAL_STORAGE)
        }
        val missing = perms.filter {
            ContextCompat.checkSelfPermission(this, it) != PackageManager.PERMISSION_GRANTED
        }
        if (missing.isNotEmpty()) permLauncher.launch(missing.toTypedArray())
    }

    inner class RequestBodyBridge {
        @JavascriptInterface
        fun storeRaw(key: String, base64Data: String) {
            pendingBodies[key] = Base64.decode(base64Data, Base64.DEFAULT)
        }

        @JavascriptInterface
        fun storeText(key: String, text: String) {
            pendingBodies[key] = text.toByteArray(Charsets.UTF_8)
        }
    }

    inner class TelpoDeviceBridge {
        @JavascriptInterface
        fun isC50HDevice(): Boolean = false

        /**
         * Enumerates ALL cameras attached to C50H:
         * 1. Android Camera2 HAL cameras (Internal / External HAL)
         * 2. USB Host UVC Video Class (class 14) cameras like OBSBOT Meet / Tiny
         */
        @JavascriptInterface
        fun listAllCamerasJson(): String {
            val out = JSONArray()
            var camera2Count = 0
            try {
                val cm = getSystemService(Context.CAMERA_SERVICE) as CameraManager
                camera2Count = cm.cameraIdList.size
                for (cid in cm.cameraIdList) {
                    val chars = cm.getCameraCharacteristics(cid)
                    val facing = chars.get(CameraCharacteristics.LENS_FACING)
                    val label = when (facing) {
                        CameraCharacteristics.LENS_FACING_FRONT -> "Kamera Depan ($cid)"
                        CameraCharacteristics.LENS_FACING_BACK -> "Kamera Belakang ($cid)"
                        CameraCharacteristics.LENS_FACING_EXTERNAL -> "Kamera Eksternal HAL ($cid)"
                        else -> "Kamera $cid"
                    }
                    out.put(JSONObject().apply {
                        put("id", "cam2:$cid")
                        put("type", "camera2")
                        put("label", label)
                    })
                }
            } catch (_: Exception) { }

            try {
                val um = getSystemService(Context.USB_SERVICE) as UsbManager
                for ((_, dev) in um.deviceList) {
                    // Skip C50H internal USB cameras already exposed by Camera2 HAL (camera 0 & 1)
                    // 0bda:5187 = RGB CAM, 090c:337b = RuiShi_Camera
                    val isInternalC50hHalCam = camera2Count >= 2 && (
                        (dev.vendorId == 0x0bda && dev.productId == 0x5187) ||
                        (dev.vendorId == 0x090c && dev.productId == 0x337b)
                    )
                    if (isInternalC50hHalCam) continue

                    var isVideo = dev.deviceClass == UsbConstants.USB_CLASS_VIDEO
                    if (!isVideo) {
                        for (i in 0 until dev.interfaceCount) {
                            if (dev.getInterface(i).interfaceClass == UsbConstants.USB_CLASS_VIDEO) {
                                isVideo = true
                                break
                            }
                        }
                    }
                    if (isVideo) {
                        val prod = dev.productName?.takeIf { it.isNotBlank() } ?: "USB UVC Camera"
                        out.put(JSONObject().apply {
                            put("id", "uvc:${dev.vendorId}:${dev.productId}")
                            put("type", "usb_uvc")
                            put("label", "$prod (USB UVC)")
                            put("vendorId", dev.vendorId)
                            put("productId", dev.productId)
                            put("deviceName", dev.deviceName)
                        })
                    }
                }
            } catch (_: Exception) { }
            return out.toString()
        }

        @JavascriptInterface
        fun startUsbUvcStream(vendorId: Int, productId: Int): String {
            return try {
                uvcStreamServer?.stop()
                val srv = UsbUvcStreamServer(vendorId, productId, uvcSurfaceView)
                val port = srv.start()
                uvcStreamServer = srv
                JSONObject().apply {
                    put("baseUrl", "http://127.0.0.1:$port")
                }.toString()
            } catch (e: Exception) {
                android.util.Log.e("MainActivity", "startUsbUvcStream failed", e)
                JSONObject().apply {
                    put("error", e.message ?: "startUsbUvcStream failed")
                }.toString()
            }
        }

        @JavascriptInterface
        fun stopUsbUvcStream() {
            uvcStreamServer?.stop()
            uvcStreamServer = null
        }

        @JavascriptInterface
        fun openUsbUvcCamera(vendorId: Int, productId: Int, label: String) {
            runOnUiThread {
                val photo = File(cacheDir, "c50h_uvc_${System.currentTimeMillis()}.jpg")
                cameraPhotoFile = photo
                val intent = Intent(this@MainActivity, UvcCameraActivity::class.java).apply {
                    putExtra(UvcCameraActivity.EXTRA_OUTPUT_PATH, photo.absolutePath)
                    putExtra(UvcCameraActivity.EXTRA_VENDOR_ID, vendorId)
                    putExtra(UvcCameraActivity.EXTRA_PRODUCT_ID, productId)
                    putExtra(UvcCameraActivity.EXTRA_LABEL, label)
                }
                nativeCameraLauncher.launch(intent)
            }
        }

        @JavascriptInterface
        fun openUvcScanner() {
            runOnUiThread {
                val photo = File(cacheDir, "c50h_uvc_${System.currentTimeMillis()}.jpg")
                cameraPhotoFile = photo
                val photoUri = FileProvider.getUriForFile(this@MainActivity, "${packageName}.fileprovider", photo)
                val camIntent = Intent(MediaStore.ACTION_IMAGE_CAPTURE).apply {
                    putExtra(MediaStore.EXTRA_OUTPUT, photoUri)
                }
                nativeCameraLauncher.launch(camIntent)
            }
        }
    }

    inner class AndroidPrintBridge {
        @JavascriptInterface
        fun printCurrentPage() {
            runOnUiThread {
                val pm = getSystemService(PRINT_SERVICE) as PrintManager
                val adapter = webView.createPrintDocumentAdapter("Berita_Acara_Form4T")
                pm.print("Berita_Acara_Form4T", adapter, PrintAttributes.Builder().build())
            }
        }
    }

    override fun onDestroy() {
        uvcStreamServer?.stop()
        uvcStreamServer = null
        super.onDestroy()
    }

    override fun onBackPressed() {
        if (webView.canGoBack()) {
            webView.goBack()
        } else {
            super.onBackPressed()
        }
    }
}
