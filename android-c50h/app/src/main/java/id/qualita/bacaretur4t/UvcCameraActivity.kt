package id.qualita.bacaretur4t

import android.app.Activity
import android.graphics.Color
import android.hardware.usb.UsbDevice
import android.os.Bundle
import android.view.Gravity
import android.view.Surface
import android.view.SurfaceHolder
import android.view.SurfaceView
import android.view.ViewGroup
import android.widget.Button
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import com.herohan.uvcapp.CameraException
import com.herohan.uvcapp.CameraHelper
import com.herohan.uvcapp.ICameraHelper
import com.herohan.uvcapp.IImageCapture
import java.io.File

/**
 * Native USB UVC camera preview & capture activity (e.g. OBSBOT Meet SE).
 * Uses Android USB Host API via UVCAndroid so non-rooted devices can stream
 * external USB webcams that are not exposed through Camera2 HAL.
 */
class UvcCameraActivity : AppCompatActivity() {

    companion object {
        const val EXTRA_OUTPUT_PATH = "output_path"
        const val EXTRA_VENDOR_ID = "vendor_id"
        const val EXTRA_PRODUCT_ID = "product_id"
        const val EXTRA_LABEL = "camera_label"
    }

    private var cameraHelper: ICameraHelper? = null
    private var previewSurface: Surface? = null
    private var isCameraOpened = false
    private var targetVendorId: Int = -1
    private var targetProductId: Int = -1
    private var outputPath: String = ""

    private lateinit var statusText: TextView
    private lateinit var captureBtn: Button

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        targetVendorId = intent.getIntExtra(EXTRA_VENDOR_ID, -1)
        targetProductId = intent.getIntExtra(EXTRA_PRODUCT_ID, -1)
        val camLabel = intent.getStringExtra(EXTRA_LABEL) ?: "Kamera USB UVC"
        outputPath = intent.getStringExtra(EXTRA_OUTPUT_PATH)
            ?: File(cacheDir, "uvc_${System.currentTimeMillis()}.jpg").absolutePath

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Color.parseColor("#0B1120"))
            layoutParams = ViewGroup.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.MATCH_PARENT
            )
        }

        val header = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(32, 28, 32, 20)
            setBackgroundColor(Color.parseColor("#0F172A"))
        }
        val titleText = TextView(this).apply {
            text = camLabel
            setTextColor(Color.WHITE)
            textSize = 18f
        }
        statusText = TextView(this).apply {
            text = "Menghubungkan kamera USB..."
            setTextColor(Color.parseColor("#94A3B8"))
            textSize = 13f
        }
        header.addView(titleText)
        header.addView(statusText)

        val previewContainer = FrameLayout(this).apply {
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                0,
                1f
            )
        }
        val surfaceView = SurfaceView(this).apply {
            layoutParams = FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT,
                FrameLayout.LayoutParams.MATCH_PARENT,
                Gravity.CENTER
            )
        }
        previewContainer.addView(surfaceView)

        val footer = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
            setPadding(24, 20, 24, 28)
            setBackgroundColor(Color.parseColor("#0F172A"))
        }
        val cancelBtn = Button(this).apply {
            text = "Batal"
            setTextColor(Color.WHITE)
            setBackgroundColor(Color.parseColor("#334155"))
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
                marginEnd = 16
            }
            setOnClickListener {
                setResult(Activity.RESULT_CANCELED)
                finish()
            }
        }
        captureBtn = Button(this).apply {
            text = "Ambil Foto & Scan"
            isEnabled = false
            setTextColor(Color.WHITE)
            setBackgroundColor(Color.parseColor("#16A34A"))
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 2f)
            setOnClickListener { capturePhoto() }
        }
        footer.addView(cancelBtn)
        footer.addView(captureBtn)

        root.addView(header)
        root.addView(previewContainer)
        root.addView(footer)
        setContentView(root)

        surfaceView.holder.addCallback(object : SurfaceHolder.Callback {
            override fun surfaceCreated(holder: SurfaceHolder) {
                previewSurface = holder.surface
                if (isCameraOpened) {
                    previewSurface?.let { cameraHelper?.addSurface(it, false) }
                }
            }

            override fun surfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) {}

            override fun surfaceDestroyed(holder: SurfaceHolder) {
                previewSurface?.let { cameraHelper?.removeSurface(it) }
                previewSurface = null
            }
        })

        initCameraHelper()
    }

    private fun isMatchingDevice(device: UsbDevice): Boolean {
        return (targetVendorId < 0 || device.vendorId == targetVendorId) &&
            (targetProductId < 0 || device.productId == targetProductId)
    }

    private fun initCameraHelper() {
        val helper = CameraHelper()
        cameraHelper = helper
        helper.setStateCallback(object : ICameraHelper.StateCallback {
            override fun onAttach(device: UsbDevice?) {
                if (device != null && isMatchingDevice(device)) {
                    runOnUiThread {
                        statusText.text = "Meminta izin USB untuk ${device.productName ?: "Kamera"}..."
                    }
                    helper.selectDevice(device)
                }
            }

            override fun onDeviceOpen(device: UsbDevice?, isFirstOpen: Boolean) {
                runOnUiThread { statusText.text = "Membuka stream kamera USB..." }
                helper.openCamera()
            }

            override fun onCameraOpen(device: UsbDevice?) {
                isCameraOpened = true
                previewSurface?.let { helper.addSurface(it, false) }
                helper.startPreview()
                runOnUiThread {
                    statusText.text = "Kamera USB aktif — arahkan ke Form 4T"
                    captureBtn.isEnabled = true
                }
            }

            override fun onCameraClose(device: UsbDevice?) {
                isCameraOpened = false
                runOnUiThread { captureBtn.isEnabled = false }
            }

            override fun onDeviceClose(device: UsbDevice?) {
                isCameraOpened = false
            }

            override fun onDetach(device: UsbDevice?) {
                isCameraOpened = false
                runOnUiThread {
                    captureBtn.isEnabled = false
                    statusText.text = "Kamera USB dilepas"
                }
                helper.closeCamera()
            }

            override fun onCancel(device: UsbDevice?) {
                runOnUiThread {
                    captureBtn.isEnabled = false
                    statusText.text = "Izin USB dibatalkan"
                }
            }

            override fun onError(device: UsbDevice?, e: CameraException?) {
                runOnUiThread {
                    statusText.text = "Error kamera USB: ${e?.message ?: "tidak diketahui"}"
                    captureBtn.isEnabled = false
                }
            }
        })

        val attached = helper.deviceList
        val target = attached?.firstOrNull { isMatchingDevice(it) } ?: attached?.firstOrNull()
        if (target != null) {
            statusText.text = "Memilih ${target.productName ?: "Kamera USB"}..."
            helper.selectDevice(target)
        }
    }

    private fun capturePhoto() {
        val helper = cameraHelper ?: return
        captureBtn.isEnabled = false
        statusText.text = "Mengambil foto..."

        val outFile = File(outputPath)
        outFile.parentFile?.mkdirs()
        val options = IImageCapture.OutputFileOptions.Builder(outFile).build()
        helper.takePicture(options, object : IImageCapture.OnImageCaptureCallback {
            override fun onImageSaved(outputFileResults: IImageCapture.OutputFileResults) {
                runOnUiThread {
                    setResult(Activity.RESULT_OK)
                    finish()
                }
            }

            override fun onError(imageCaptureError: Int, message: String, cause: Throwable?) {
                runOnUiThread {
                    Toast.makeText(this@UvcCameraActivity, "Gagal ambil foto: $message", Toast.LENGTH_SHORT).show()
                    captureBtn.isEnabled = true
                    statusText.text = "Siap — coba ambil foto lagi"
                }
            }
        })
    }

    override fun onDestroy() {
        super.onDestroy()
        cameraHelper?.releaseAll()
        cameraHelper = null
    }
}
