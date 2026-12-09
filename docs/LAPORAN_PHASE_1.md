# Laporan progres GENESIS Phase 1

**Branch:** `hybrid/p1` · **Commit implementasi terakhir yang diverifikasi:** `ec27efe`

**Status:** Phase 1 belum selesai. Perubahan hybrid masih lokal.

Rust tetap menjadi satu-satunya pemilik sesi dan perubahan state simulasi. CUDA menjalankan komputasi. Go menyediakan CLI dan MCP, sedangkan Tauri menampilkan sesi yang sama. Jalur Rust CLI tetap tersedia.

| Bagian | Hasil yang terverifikasi | Belum selesai |
|---|---|---|
| M0 · Lingkungan | Setelah SSD eksternal kembali terdeteksi, `doctor --json` menjalankan 2 uji CUDA di RTX 4050 Laptop (SM 8.9). Keduanya lulus. | Hasil ini hanya berlaku untuk perangkat yang diuji. |
| M1 · Sesi | Rust CLI, Go CLI, dan Go MCP membaca state yang sama. Rust menolak revisi basi. Job tetap berjalan setelah proses MCP ditutup, dan proses baru dapat membatalkannya. | Matriks penerimaan lengkap untuk semua perintah dan kegagalan. |
| M2 · Memori dan numerik | Ledger scratch mencatat 256 B untuk 4 sesi, lalu 64 B setelah 3 sesi ditutup. Alokasi CUDA di luar ledger tidak mengubah hitungan scratch yang dimiliki engine. | A19: cakupan seluruh jenis alokasi dan deduplikasi memori bersama. Angka scratch bukan total VRAM atau residensi fisik. |
| M3–M4 · Mekanika dan tracer | Empat tes kontak CUDA lulus. Pada uji Step dua partikel, tahap kontak menurunkan penetrasi dari sekitar 0,13 µm menjadi nyaris nol. Inventori tracer tetap terjaga dalam uji itu. | A21: kontak padat, kestabilan jangka panjang, dan cakupan pemulihan state saat solver gagal. |
| M5 · Checkpoint dan agen | Rust CLI memulihkan checkpoint setelah daemon dimulai ulang. Library Go menyimpan pada tick 3, memulihkan sesi baru, lalu melanjutkan ke tick 4. Profil Hermes sementara menguji `Status`, `Step`, dan `Pause` melalui Go MCP. | A22: cakupan lengkap state dan kegagalan lintas adapter. Operasi checkpoint Go belum tersedia melalui Go CLI atau MCP. |
| M6 · Interop grafis | Vulkan menggambar dua frame offscreen dari partikel sesi Rust. CUDA menulis ke buffer Vulkan bersama 4.096 B tanpa menyalin posisi partikel melalui CPU. Uji piksel membuktikan partikel berpindah. | Pengujian ini tidak mencakup presentasi di jendela Tauri. |
| M7 · Validasi dan tolok ukur | Tes kontak lulus tanpa sanitizer. Dua versi Compute Sanitizer berhenti sebelum panggilan CUDA pertama dapat diinstrumentasi. | A16 terblokir di perangkat ini. Audit alokasi, tolok ukur terpadu, dan pelacakan waktu masih terbuka. Tidak ada hasil performa baru pada tahap ini. |
| M8 · Desktop | Tauri menampilkan partikel `0:1` dengan koordinat SI yang sama seperti Rust CLI. Step, Play, Pause, Save/Restore, dan pembatalan job lulus. Tampilan yang diuji menggunakan snapshot terbatas melalui CPU. | A23: presentasi Vulkan yang terlihat di jendela utama, memakai partikel dari sesi daemon yang sama. |

**Pekerjaan aktif:** uji `--draw-daemon` lulus pada `19d5083`. Rust CLI memajukan sesi `s1` ke tick 1, revisi 3. Daemon mengisi buffer Vulkan dari partikel yang tersimpan di GPU; Vulkan menggambarnya offscreen dan pikselnya cocok dengan hasil yang diharapkan. Posisi partikel tidak melewati CPU. Uji ini memakai satu buffer baru. Penggunaan ulang buffer dan penanganan putus komunikasi masih perlu diuji sebelum jalur ini dipasang di viewport Tauri.

Perintah uji, hasil, dan batas pengukuran ada di [STATUS.md](STATUS.md). Cakupan tiap kriteria penerimaan ada di [HYBRID_ACCEPTANCE.md](HYBRID_ACCEPTANCE.md) dan [PHASE_1.md](PHASE_1.md).
