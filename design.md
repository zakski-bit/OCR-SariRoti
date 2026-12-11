# Arsitektur UI/UX & Spesifikasi Desain — Baca Retur (Form 4T)

Dokumen ini merangkum arsitektur informasi, sistem token warna (*Light* & *Dark Mode* standar WCAG AA), logika *badge* & *guardrail*, serta tata letak responsif lintas perangkat (*Clean Split-Screen Workbench*).

---

## 1. Arsitektur Informasi & Perbaikan Logika

### 1.1 Navigasi Utama Tunggal (4 Tahap)
* **Tanpa Duplikasi Tab Bar:** Seluruh aplikasi hanya menggunakan **satu** sistem navigasi 4 tahap:
  1. `1. Citra Dokumen` (`uploadTab`)
  2. `2. Hasil Baca & Triage` (`tableTab`)
  3. `3. Komparasi` (`compareTab`)
  4. `4. Audit & CER` (`disputeTab`)
* Bar navigasi kedua di bawah KPI dihapus.

### 1.2 Pemetaan State Badge
| Menu Navigasi | Nilai Badge | Warna Light Mode | Warna Dark Mode | Sumber Data |
| :--- | :--- | :--- | :--- | :--- |
| `2. Hasil Baca & Triage` | Jumlah baris `QUARANTINE` (mis. `3`) | `#FEF3C7` bg / `#92400E` teks (Amber) | `rgba(245,158,11,0.22)` bg / `#FCD34D` teks | Live `activeData.filter(x => x.status === 'QUARANTINE').length` |
| `4. Audit & CER` | Jumlah keputusan Audit Log (mis. `44`) | `#E2E8F0` bg / `#334155` teks (Netral) | `#334155` bg / `#E2E8F0` teks | Live `auditTrailLogs.length` |

*(Jika jumlah karantina `0`, badge pada Tab 2 berubah menjadi hijau terverifikasi `0` atau badge `Siap`.)*

### 1.3 Format Angka Standar Indonesia (`id-ID`)
* Seluruh formatter angka menggunakan `Number(val).toLocaleString('id-ID')` sehingga pemisah ribuan konsisten menggunakan **titik** (`3.379 pcs`, `2.034 pcs`, `1.200 baris`).

### 1.4 Guardrail Ekspor & Aksi Destruktif
* **Dropdown `Ekspor`:** Menggabungkan `Ekspor Excel (.xlsx)`, `Berita Acara (Cetak/PDF)`, dan `Unduh CSV` ke dalam satu dropdown di topbar/header bar.
  * Jika `quarantinedCount > 0`, tombol `Ekspor` menampilkan badge peringatan amber (`! 3 Karantina`).
  * Mengklik opsi ekspor saat `quarantinedCount > 0` memicu **Modal Konfirmasi Guardrail Ekspor** yang mengingatkan operator bahwa masih ada baris karantina yang belum diverifikasi, dengan opsi *Lanjutkan Ekspor* atau *Tinjau Karantina Dulu*.
* **Menu Overflow `⋮` & Konfirmasi `Reset Lembar`:**
  * Tombol destruktif `Reset Lembar` dipisahkan dari `+ Foto Baru` dan `Kamera`, ditempatkan di dalam menu overflow `⋮` dengan gaya *danger outline* (`#DC2626` / `#F87171`).
  * Mengklik `Reset Lembar` wajib melewati **Modal Konfirmasi Reset** sebelum memanggil `POST /api/documents/reset-defaults`.

---

## 2. Token Warna (WCAG AA >= 4.5:1) & Tipografi

### 2.1 Tipografi
* **Utama (UI, KPI, Qty, Tabel OCR):** `"Segoe UI", system-ui, -apple-system, sans-serif` dengan `font-variant-numeric: tabular-nums` agar seluruh kolom angka sejajar vertikal.
* **Monospace (Khusus Metadata Teknis):** `"Consolas", monospace` hanya untuk kode PLU, kode batch, resolusi piksel (`768 x 1024 px`), dan ID dokumen.

### 2.2 Token Warna Light & Dark Mode
| Token | Light Mode | Dark Mode | Kontras & Penggunaan |
| :--- | :--- | :--- | :--- |
| `--bg-canvas-page` | `#F4F3EE` | `#0B0F19` (Obsidian) | Latar utama halaman |
| `--bg-surface` | `#FFFFFF` | `#111827` (Slate 900) | Kartu, tabel, modal |
| `--bg-surface-alt` | `#EAE8E0` | `#1E293B` (Slate 800) | Header tabel, strip sekunder |
| `--text-primary` | `#18201E` | `#F8FAFC` (Slate 50) | Teks utama (> 12:1) |
| `--text-secondary` | `#4B5552` | `#CBD5E1` (Slate 300) | Label & deskripsi (> 5.5:1) |
| `--border-subtle` | `#D1D0C7` | `#334155` (Slate 700) | Garis pemisah tipis |
| `--accent-primary` | `#1E40AF` / `#233F4A` | `#38BDF8` (Sky 400) | Aksi primer & tab aktif |
| `--btn-excel-bg` | `#047857` (teks `#FFFFFF`) | `#059669` (teks `#FFFFFF`) | Rasio kontras > 4.5:1 di kedua mode |
| `--btn-secondary-text` | `#1E293B` | `#F1F5F9` | Tombol `+ Foto Baru`, `Kamera` (> 10:1) |
| `--status-warn-text` | `#92400E` (bg `#FEF3C7`) | `#FCD34D` (bg `rgba(245,158,11,0.18)`) | Status Karantina |
| `--status-ok-text` | `#065F46` (bg `#D1FAE5`) | `#34D399` (bg `rgba(16,185,129,0.18)`) | Terverifikasi / Operator |
| `--danger-text` | `#B91C1C` | `#FCA5A5` | Aksi destruktif (`Reset Lembar`, hapus) |

* **Anti-AI Slop:** Tidak ada elemen `animate-pulse` atau titik hijau berkedip di seluruh aplikasi.

---

## 3. Struktur Layout Responsif Multi-Device

### 3.1 Desktop (`>= 1024px`) — *Clean Split-Screen Workbench*
* **Top Header Ringkas (`~52px`):** Brand `4T Baca Retur`, 4 tab navigasi utama, dropdown `Ekspor`, toggle `Mode Gelap`, dan menu `⋮` (`Reset Lembar`).
* **Strip Switcher & KPI Padat (`~44px` + `~56px`):** Switcher dokumen inline di kiri + 4 kartu KPI horizontal tipis di bawahnya, sehingga **>= 65–75% tinggi viewport** langsung ditempati oleh **Kanvas Citra Dokumen** (`min-h-[calc(100vh-235px)]`) di kiri (8–9 kolom) dan **Panel Inspeksi & Karantina** di kanan (3–4 kolom).

### 3.2 Tablet (`768px – 1023px`)
* Header dan navigasi 4 tahap tetap rapi; label tab dapat diringkas jika sempit.
* Switcher dokumen menggunakan strip horizontal scroll (`overflow-x-auto`).
* Grid KPI otomatis membentuk **2x2** (`grid-cols-2`).
* Split-screen bertumpuk rapi dengan kanvas tetap mendominasi bagian atas.

### 3.3 Mobile (`< 768px`)
* **Sticky Bottom Navigation Bar:** 4 tahap utama dipindahkan ke bottom bar tetap (`fixed bottom-0 inset-x-0 z-40`) dengan tinggi target sentuh minimal **44x44px** (`min-h-[48px]`).
* **Compact Document Switcher:** Horizontal scroll strip di bawah topbar agar mudah berpindah lembar dengan satu sentuhan.
* **Collapsible Drawer (`Dokumen Terpilih & Filter Kontras`):** Pada layar mobile, panel kontrol kanan diciutkan menjadi drawer/accordion yang dapat dibuka-tutup agar kanvas foto tetap lega.
* **Touch Gesture Kanvas:** Mendukung *pinch-to-zoom* (2 jari) dan *drag/pan* (1 jari) pada kanvas, serta teks petunjuk adaptif (menampilkan petunjuk sentuh pada perangkat layar sentuh / mobile, bukan `Ctrl + Scroll`).
