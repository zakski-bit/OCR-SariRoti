# Arsitektur Teknis: High-Speed Vision QC (YOLOv12) & Intelligent OCR Dokumen

## 1. Mengapa YOLOv12 Sangat Cocok untuk QC 86 Jenis Roti?
YOLOv12 memperkenalkan arsitektur **Area Attention** yang menggabungkan efisiensi CNN dengan kekuatan representasi Vision Transformer (ViT). Untuk kebutuhan pabrik roti berkecepatan tinggi:

1. **Kemampuan Membedakan 86 Varian Mirip (Fine-Grained Classification):**
   * Roti tawar kupas vs tawar spesial vs gandum kupas memiliki visual tekstur yang sangat mirip.
   * Modul *Area Attention* pada YOLOv12 mampu memfokuskan ekstraksi fitur pada area kritis: pola sablon kemasan (warna font, berat bersih 49G vs 55G, logo varian) bukan hanya bentuk luar roti.

2. **Benchmark Latensi pada NVIDIA Mini PC (RTX 4060 / Jetson Orin):**
   * Kecepatan conveyor: $100\text{ roti/menit} \rightarrow 1\text{ roti per } 600\text{ ms}$.
   * Latensi inferensi YOLOv12-Nano/Small (TensorRT FP16): **3.8 ms – 6.2 ms**.
   * Margin waktu tersedia (*headroom*): $>95\%$, memungkinkan eksekusi multi-task:
     - Klasifikasi varian roti (1 dari 86 kelas)
     - Deteksi cacat kemasan (seal bocor, kemasan kembung/kempes)
     - Deteksi cacat visual roti (overbake/gosong, gosong belang, bentuk penyok)
     - Pengiriman sinyal digital GPIO / Modbus ke *pneumatic rejection pusher* dalam waktu $<15\text{ ms}$.

---

## 2. Pipeline OCR 6-Tahap Sesuai Blueprint Industri
Berdasarkan diagram arsitektur yang Anda unggah:
1. **Image Acquisition:** Pengambilan gambar surat jalan/kertas retur via kamera flatbed/overhead mini PC.
2. **Advanced Preprocessing:** Auto-deskew (rotasi $90^\circ$ otomatis), CLAHE (Contrast Limited Adaptive Histogram Equalization), Denoising, dan Morphological Closing untuk menyambungkan titik dot-matrix yang renggang.
3. **AI-Based Text Detection & Segmentation:** Deteksi baris dan sel tabel (DocLayout-YOLO / DBNet).
4. **ML Recognition:** Pengenalan karakter khusus dot-matrix fixed-pitch (PaddleOCR v4 SVTR / Surya OCR).
5. **Contextual Postprocessing & Error Correction:**
   * Levenshtein Distance matching terhadap master catalog 86 produk.
   * Aturan format regex (PLU = numerik, QTY = integer, Satuan = BAG / PCS).
   * Flagging otomatis jika terjadi ink smudge (seperti `85` vs `55`, `48` vs `43`, `66` vs `65`).
6. **Structured Data Export & Workflow Integration:**
   * Ekstraksi ke format JSON / CSV / ERP SAP.
   * Pencocokan silang (*Cross-validation*) dengan counter fisik conveyor.
