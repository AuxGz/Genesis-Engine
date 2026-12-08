# Audit waktu kompilasi GENESIS

**Hasil terbaru:** [Paralelisme Cargo pada `24e5749`](#paralelisme-cargo-pada-24e5749), termasuk rekomendasi job count, sccache, dan verifikasi invalidation Tauri. Angka di bagian awal ini adalah pengukuran serial terdahulu, bukan hasil matriks paralel.

Baseline `c578304`. Uji Windows native: `rustc 1.100.1 (20ddd0171 2026-11-25)`, Cargo `1.100.1 (3acc79c0c 2026-11-05)`, host `x86_64-pc-windows-gnullvm`, LLVM rustc `23.1.5`, LLVM-MinGW clang `23.1.4`. Profil `dev` tanpa override optimisasi/debug, `--locked --offline -j1`, satu benchmark aktif. Clean berarti direktori artefak Cargo baru, bukan cache OS yang dikosongkan. Angka satu sampel tidak mewakili median; uji A/B memiliki tiga sampel per variasi.

## Hasil

| Skenario | Waktu | Cakupan |
|---|---:|---|
| Headless clean `build --workspace` | 192,556 detik | 57 unit Cargo |
| Headless build tanpa perubahan | 0,502 detik | 0 unit Cargo |
| Headless incremental setelah edit `genesis-engine/src/session.rs` | 9,865 dan 10,369 detik | Kedua uji membangun engine dan CLI, serta menjalankan `build.rs` pada baseline |
| Edit `genesis-cli/src/daemon.rs` | 6,611 detik | Hanya CLI; clang/linker 3,574 detik |
| Edit `genesis-core/src/command.rs` | 11,507 detik | Core, engine, CLI |
| Edit `kernels/contact_counts.ptx` | 10,329 detik | Engine dan CLI; tidak mengompilasi ulang CUDA C++ |
| Headless clean `check --workspace` | 93,091 detik | 57 unit, termasuk host build scripts/proc macro |
| Headless `check` tanpa perubahan | 0,445 detik | 0 unit Cargo |
| Clean `check -p genesis-core` | 55,324 detik | 35 unit. Label lama `targeted-core-noop` pada data mentah keliru; ini check clean |
| Frontend `svelte-check && vite build` | 19,611 detik | Dependensi npm sudah tersedia; tidak termasuk instalasi |
| Build frontend setelah edit `App.svelte` | 12,786 detik | Perintah yang sama; bukan HMR |
| Tauri native clean, `c95b827` | 904,495 detik | 334 unit Cargo; direktori target baru, tanpa bundling installer |
| Tauri native tanpa perubahan, `c95b827` | 2,186 detik | 0 unit Cargo |
| Edit Rust Tauri, `c95b827` | 21,659 detik | 2 unit Cargo; proses clang/linker 8,375 detik |
| Tauri native `check` pertama setelah build, `c95b827` | 573,034 detik | 258 unit; artefak `build` tidak menggantikan semua metadata `check` |

Pada `c95b827`, build frontend memerlukan 15,447 detik dan rebuild setelah edit `App.svelte` 12,133 detik. Dependensi npm sudah terpasang. Pada build native clean, unit `windows` memerlukan 111,54 detik, library `genesis-desktop` 56,62 detik, `tauri-utils` 37,80 detik, dan `ash` 37,67 detik. Proses clang/linker terakhir memerlukan 10,961 detik. Percobaan awal pada `c578304` berhenti pada batas 570 detik; proses lanjutan 507,810 detik memakai artefak parsial. Kedua angka tersebut tidak dijumlahkan sebagai waktu clean build.

### Rust, linker, dan CUDA

- Clean headless: `cudarc` 48,07 detik (frontend 15,62; codegen 32,45), `genesis-engine` 21,68, `windows-sys` 16,04, `genesis-core` 15,31, `genesis-cli` 15,00. Waktu per unit berasal dari Cargo dan bisa mencakup linking; ini bukan profil LLVM pass atau bukti overhead monomorfisasi.
- Proses clang/linker tercatat 14 kali dengan total 7,710 detik. Pengukuran ini adalah waktu proses clang termasuk driver dan linker, bukan estimasi hasil pengurangan waktu Cargo. Linking lebih terasa pada edit CLI daripada pada clean build.
- NVRTC **12.4** diuji terpisah dengan `--gpu-architecture=compute_89 --std=c++14`. Median tiga kompilasi hangat: `contact_pair_offsets.cu` **55,281 ms**, `contact_pair_emit.cu` **75,087 ms**. Kompilasi pertama masing-masing 253,231 dan 78,055 ms. Hash PTX sama pada empat pengulangan masing-masing. Ini kompilasi lokal C++ → PTX, bukan peluncuran GPU atau bagian dari Cargo. `build.rs` tidak memanggil NVRTC; `include_str!` mendeteksi perubahan PTX.

## Perubahan yang terbukti

`crates/genesis-engine/build.rs` kini hanya meminta rerun saat skripnya sendiri berubah. Cargo tetap memisahkan build menurut target. `GENESIS_TARGET` masih dilaporkan sebagai `x86_64-pc-windows-gnullvm`; `doctor` lulus dua smoke run CUDA, dan `checkpoint_owner_capture` lulus di RTX 4050 Laptop GPU.

| Edit engine pada target yang sudah dipanaskan | Sampel (detik) | Median | Rerun `build.rs` |
|---|---|---:|---:|
| Default: pantau semua berkas package | 10,482 / 10,769 / 13,556 | 10,769 | 3/3 |
| Eksplisit: pantau `build.rs` | 8,263 / 8,981 / 10,624 | 8,981 | 0/3 |

Median lebih pendek **16,6% pada percobaan ini**. A/B dilakukan berurutan dalam direktori artefak terpisah, bukan teracak atau diselang-seling; run priming juga berbeda. Tidak semua selisih waktu berasal dari eksekusi skrip itu sendiri. Bukti deterministiknya adalah satu unit build script tidak dijalankan pada ketiga edit. Lockfile, profil release, algoritma, dan kernel produksi tidak diubah.

### Build Tauri tanpa perubahan: 19,057 → 1,520 detik

Log `-vv` menunjukkan pemicunya: `the file capabilities is missing`. `tauri-build` mendaftarkan direktori itu sebagai input. Saat direktori tidak ada, Cargo selalu menjalankan ulang build script dan mengompilasi serta menautkan kembali aplikasi. Perbaikan menambahkan `capabilities/README.md` yang dilacak Git. Parser Tauri tidak memperlakukan Markdown sebagai berkas izin. Hash keempat keluaran `capabilities.json` dan `acl-manifests.json` dari build/check tetap identik.

| Tauri native, tanpa edit | Sampel (detik) | Median | Unit Cargo per sampel |
|---|---|---:|---|
| Direktori hilang | 19,057 / 19,457 / 16,135 | 19,057 | 3 / 3 / 3 |
| Direktori berisi dokumentasi saja | 1,522 / 1,520 / 1,426 | 1,520 | 0 / 0 / 0 |

Median lebih pendek **92,0%** pada uji tanpa edit ini. Edit `src-tauri/src/lib.rs` masih membangun aplikasi seperti seharusnya: 11,457 detik (satu sampel), dibanding 18,106 detik pada percobaan sebelumnya tanpa perbaikan. Jangan memakai selisih dua sampel edit tersebut sebagai estimasi yang stabil. Di build lanjutan, unit terbesar adalah `windows` 133,70 detik, diikuti library `genesis-desktop` 52,56 dan `ash` 36,88. clang/linker untuk binari Tauri memerlukan 7,957 detik pada build lanjutan. Uji aplikasi Windows dijalankan dari binari yang dibangun dengan perbaikan: Step/Play/Pause, resize child window, pembatalan job, dan pemulihan checkpoint lulus. Uji ini bukan bukti tampilan partikel zero-copy.

### Keputusan

- Gunakan `cargo check -p genesis-core` untuk perubahan yang hanya menyentuh kontrak core, `cargo check -p genesis-engine` untuk pemeriksaan tipe engine, dan build/test `genesis-cli` saat perlu menjalankan binari. Pertahankan target-dir tetap untuk masing-masing siklus kerja. Jangan memakai artefak dari folder target lain untuk mengklaim tes build baru.
- Tauri sudah merupakan workspace terpisah; perubahan Rust headless tidak memerlukan build Tauri. Perubahan frontend saja cukup diperiksa melalui `npm run build`; perubahan Rust desktop bisa diperiksa dengan Cargo pada manifest Tauri. Native build dan launch tetap diperlukan untuk acceptance. Installer bundle tidak diukur di sini.
- `sccache` tidak ditemukan dan tidak dipasang. Tidak ada data hit rate atau speedup. Pertahankan incremental dan linker saat ini.

### Debug info untuk build dev headless

| `cargo build --workspace`, `c95b827` | Clean, satu sampel | Rebuild setelah edit engine, detik | Median rebuild | Ukuran `genesis.exe` |
|---|---:|---|---:|---:|
| Default, `-C debuginfo=2` | 161,986 detik | 5,216 / 5,249 / 5,285 | 5,249 detik | 55.067.648 byte |
| `-C debuginfo=line-tables-only` | 127,326 detik | 5,722 / 5,331 / 5,069 | 5,331 detik | 18.194.944 byte |

Sampel clean dengan `line-tables-only` lebih singkat 21,4%; median rebuild setelah edit tidak membaik. Masing-masing binari lulus dua smoke run CUDA melalui `doctor`. Gunakan opsi ini hanya bila ukuran binari atau waktu clean build penting dan informasi variabel lokal serta tipe di debugger tidak diperlukan. Konfigurasi default, profil release, lockfile, dan kernel tidak berubah. Audit ini tidak membandingkan throughput simulasi dari kedua binari dev.

Perintah opsional untuk build dev headless. Gunakan target terpisah agar pergantian debug info tidak membatalkan cache build harian:

```bash
cargo +stable-x86_64-pc-windows-gnullvm build --locked --offline -j1 --workspace \
  --target-dir .genesis-local/tmp/dev-line-tables \
  --config 'profile.dev.debug="line-tables-only"'
```

## Paralelisme Cargo pada `24e5749`

Pengujian memakai Rust `1.100.1`, Cargo `1.100.1`, LLVM-MinGW `23.1.4`, profil dev bawaan, dan lockfile yang sama. Setiap clean build mendapat direktori target dan intermediate baru. Tidak ada dua build benchmark yang berjalan bersamaan. `auto` berarti argumen `-j` tidak diberikan; host memiliki 16 CPU logis. Cache OS tidak dikosongkan.

### Headless

| Jobs | Clean, 3 sampel (detik) | Median clean | Median edit engine | Median tanpa edit | Puncak RAM sistem, tertinggi (MiB) | CPU sibuk saat clean, 3 sampel (%) |
|---|---:|---:|---:|---:|---:|---:|
| `-j1` | 93,793 / 76,108 / 75,544 | 76,108 | 7,895 | 0,178 | 10.122 | 22,4 / 10,9 / 11,2 |
| `-j2` | 60,026 / 53,081 / 50,966 | 53,081 | 8,664 | 0,190 | 10.301 | 31,1 / 14,7 / 13,6 |
| `-j4` | 48,658 / 42,373 / 37,930 | 42,373 | 8,075 | 0,185 | 10.458 | 31,1 / 23,2 / 18,7 |
| `-j8` | 40,940 / 39,419 / 38,287 | 39,419 | 8,025 | 0,188 | 10.515 | 28,9 / 27,1 / 20,1 |
| `auto` | 41,353 / 38,639 / 35,782 | 38,639 | 8,369 | 0,185 | 10.791 | 24,1 / 28,4 / 21,3 |

| Jobs | Edit engine, 3 sampel (detik) | Tanpa edit, 3 sampel (detik) |
|---|---|---|
| `-j1` | 8,543 / 7,895 / 7,252 | 0,266 / 0,178 / 0,167 |
| `-j2` | 9,301 / 7,022 / 8,664 | 1,679 / 0,190 / 0,170 |
| `-j4` | 8,581 / 6,956 / 8,075 | 0,212 / 0,185 / 0,177 |
| `-j8` | 8,025 / 7,816 / 8,491 | 0,188 / 0,204 / 0,164 |
| `auto` | 7,648 / 8,369 / 8,494 | 0,185 / 0,193 / 0,168 |

Masing-masing clean build menjalankan 57 unit Cargo. Rebuild setelah perubahan yang sama di `genesis-engine/src/session.rs` menjalankan dua unit dan build tanpa perubahan menjalankan nol. CPU adalah rata-rata kesibukan seluruh sistem selama build, bukan milik `rustc` saja. Puncak RAM berasal dari sampel setiap 250 ms dan dapat melewatkan lonjakan di antara dua sampel. Median clean `auto` paling rendah, tetapi `-j8` hanya terpaut 0,780 detik dengan puncak RAM teramati sekitar 276 MiB lebih rendah. Rebuild setelah edit tetap sekitar delapan detik. Belum ada perubahan default proyek berdasarkan hasil headless saja.

Perekam lama menulis beberapa proses linker ke satu TSV. Pada percobaan `-j8`, barisnya bertabrakan walau Cargo selesai. Percobaan itu tidak masuk tabel. Perekam sekarang memakai satu berkas per proses; percobaan pengganti dimulai di target kosong. Sampel sebelumnya tetap berada dalam urutan pengambilan aslinya.

Dry run `clang -### -x c AGENTS.md -o NUL` mengonfirmasi clang memanggil LLVM-MinGW `ld.lld` 23.1.4 dalam mode PE GNU (`-m i386pep`), dengan objek startup dan pustaka UCRT dari driver. Link binari `genesis.exe` memerlukan 1,186–3,116 detik di 15 clean build tersebut, diukur sebagai waktu proses clang beserta linker. Pemanggilan langsung `ld.lld` belum terbukti setara dan tidak menggantikan driver. `link.exe` dan `lld-link` bukan pengganti langsung untuk target ini.

`cargo tree --locked --offline --target x86_64-pc-windows-gnullvm -e features -i cudarc` mencatat `cudarc` 0.19.10 dengan `cuda-13000`, `driver`, `dynamic-loading`, `fallback-dynamic-loading`, `nvrtc`, dan `std`. Reverse tree Tauri mencatat `ash` 0.38.0 dengan `debug`, `loaded`, `libloading`, dan `std`. Tauri menarik `windows` 0.62.2; tree desktop juga memuat `windows-sys` 0.61.2 dan 0.101.0 melalui rantai berbeda. Entri berulang dengan versi sama pada tree tidak membuktikan jumlah kompilasi. Belum ada fitur yang dihapus dari build produksi.

### Tauri native: putaran pertama

| Jobs | Clean, 1 sampel (detik) | Tiga edit Rust (detik); median | Tiga no-op (detik); median | Puncak RAM clean (MiB) | Minimum sisa commit (MiB) | CPU clean (%) | Link akhir (detik) |
|---|---:|---|---|---:|---:|---:|---:|
| `-j1` | 486,044 | 20,168 / 18,946 / 16,672; **18,946** | 0,870 / 0,585 / 0,574; **0,585** | 11.637 | 5.721 | 11,0 | 7,880 |
| `-j2` | 284,631 | 17,770 / 17,110 / 12,964; **17,110** | 0,929 / 0,604 / 0,691; **0,691** | 11.651 | 5.452 | 17,3 | 10,498 |
| `-j4` | 263,210 | 19,507 / 13,102 / 18,481; **18,481** | 1,292 / 0,772 / 0,713; **0,772** | 11.870 | 2.184 | 35,3 | 9,522 |
| `-j8` | 226,959 | 22,235 / 21,312 / 13,789; **21,312** | 1,452 / 1,010 / 0,920; **1,010** | 11.801 | 608 | 40,6 | 10,095 |
| `auto` | 220,386 | 22,964 / 19,360 / 17,322; **19,360** | 1,320 / 0,798 / 0,791; **0,798** | 11.704 | 1.630 | 45,8 | 11,124 |

Clean build menjalankan 334 unit; edit `src-tauri/src/lib.rs` menjalankan dua unit; semua no-op menjalankan nol. Frontend selesai dalam 9,595 detik dan dibangun sekali sebelum matriks Rust dari checkout yang sama. Instalasi npm dan bundling installer tidak diukur. Sisa commit adalah ruang sebelum batas commit Windows (RAM dan pagefile), bukan RAM bebas. `auto` paling cepat pada putaran ini; `-j2` punya median edit terendah dan sisa commit lebih besar.

| Ulangan clean Tauri | Tiga sampel (detik) | Median (detik) | Puncak RAM sistem per sampel (MiB) | Minimum sisa commit per sampel (MiB) | CPU sibuk per sampel (%) |
|---|---|---:|---|---|---|
| `-j2` | 284,631 / 388,040 / 362,911 | **362,911** | 11.651 / 11.732 / 11.815 | 5.452 / 2.157 / 2.117 | 17,3 / 30,4 / 28,0 |
| `-j4` | 263,210 / 281,180 / 277,221 | **277,221** | 11.870 / 11.813 / 11.829 | 2.184 / 1.270 / 1.143 | 35,3 / 39,2 / 32,4 |

Dua putaran konfirmasi memakai SHA, checksum lockfile, compiler dan hash `dist/index.html` yang sama, dengan urutan bergantian dan target baru untuk setiap build. Hasil Tauri `-j1`, `-j8`, dan `auto` tetap satu sampel per konfigurasi. Load host dan kondisi cache OS tidak konstan; selisih antarputaran bukan efek jumlah job saja.

Pada clean `-j1` di matriks baru, unit library `windows` memerlukan 50,28 detik, `genesis-desktop` 31,39 detik, `ash` 21,30 detik, dan dua unit `tauri-utils` 17,04/10,41 detik. Pada headless `-j1`, `genesis-engine` memerlukan 13,21 detik dan `cudarc` 11,68 detik. Durasi unit pada job count lain berubah saat pekerjaan bertumpang tindih. Jangan menjumlahkannya sebagai waktu dinding atau membandingkan langsung angka baru dengan seri lama di revisi lain. Tidak ada penggantian linker, perubahan feature flags, atau penghapusan pustaka.

### sccache 0.20.1, profil dev `-j4`

Binari x64 dari [rilis resmi Mozilla](https://github.com/mozilla/sccache/releases/tag/v0.20.1). SHA-256 ZIP `ca500a01139e9af8d5f5a5e69b6a0dd941ed79ed3399a91cc35bba484fe732fa` cocok dengan metadata GitHub dan sidecar rilis. Server memakai loopback, cache lokal 2 GiB di E:, dan tidak diaktifkan untuk build biasa. Incremental Cargo tetap pada default.

| Kasus | Sampel (detik) | Median (detik) | Hit / (hit + miss) Rust |
|---|---|---:|---|
| Clean tanpa cache | 44,350 / 43,428 / 52,718 | **44,350** | — |
| Clean, cache kosong | 46,385 / 49,442 / 51,052 | **49,442** | 0/30 tiap sampel |
| Target baru, cache hangat, worktree sama | 34,113 / 39,924 / 40,861 | **39,924** | 26/30 tiap sampel |
| Target baru, cache hangat, worktree lain | 37,052 / 41,373 / 37,714 | **37,714** | 26/30 tiap sampel |
| Edit engine tanpa cache | 9,079 / 8,624 / 8,617 / 11,434 / 9,077 / 9,096 / 9,419 / 8,588 / 8,518 | **9,077** | — |
| Edit engine dengan cache | 10,130 / 8,394 / 9,017 / 8,839 / 9,362 / 9,394 / 8,207 / 8,332 / 7,318 | **8,839** | 0 hit, 0 miss tiap edit |

Cache hangat mencapai 86,7% dari request Rust yang punya hit/miss dan 47,3% dari 55 request total. Median target baru turun 10,0% pada worktree yang sama dan 15,0% pada worktree berbeda; cache kosong lebih lambat 11,5%. Urutan clean selalu kontrol, cache kosong, hangat, lalu lintas worktree. Karena urutan tidak diacak, selisih antara dua kasus hangat tidak membuktikan bahwa lintas worktree intrinsik lebih cepat. Rebuild engine tidak mendapat hit karena engine incremental dan binari tidak masuk cache; selisih waktu tersebut tidak membuktikan percepatan dari sccache.

Seluruh perintah Cargo selesai dengan exit 0. Statistik wrapper mencatat dua `compile_fails` pada setiap clean ber-wrapper, walau build Cargo berhasil; penyebab kedua counter itu tidak diisolasi. Sembilan eksekusi `genesis doctor --json` pada binari kontrol, cache hangat, dan lintas worktree masing-masing menjalankan dua smoke run CUDA dan lulus. Cache tetap pilihan untuk target baru atau worktree berbeda, bukan default dev harian.

### Invalidation yang diperbaiki

Di baseline, edit `icons/icon.ico` menghasilkan **0 unit**, meski Tauri membaca ikon sebagai resource Windows. Commit `6043539` menambahkan `cargo:rerun-if-changed=icons/icon.ico` khusus target Windows: edit ikon kini menjalankan build script dan dua unit Rust; no-op setelah pemulihan kembali **0 unit**. Edit `tauri.conf.json`, direktori `capabilities/`, dan perubahan `TAURI_CONFIG` tetap menjalankan build script. Edit `dist/index.html` memicu ulang dua unit Rust lewat dep-info, tanpa perlu menjalankan build script. Build script engine tetap melacak `build.rs`; `TARGET` berasal dari Cargo, dan PTX tertanam dilacak melalui dep-info rustc. Log Tauri juga memuat deklarasi `rerun-if-env-changed=REMOVE_UNUSED_COMMANDS`. Uji `TAURI_CONFIG` hanya mengganti nama produk; tidak mengubah izin.

Binari persis hasil perbaikan lulus Step, Play, Pause, resize child HWND, pembatalan job dengan 3.863 tick yang cocok dengan CLI, serta simpan/pulihkan checkpoint. Probe Vulkan masih `instances=0`; hasil ini tidak membuktikan jalur render partikel produksi.

### Pengaturan yang dipakai

- **Headless clean:** gunakan `-j8` jika sedang mengukur atau ingin membatasi penggunaan memori. `auto` hampir sama cepat pada host ini. Untuk edit biasa, pilih paket yang berubah dan pakai target yang sama; menaikkan jumlah job tidak membuktikan percepatan pada rebuild dua unit.
- **Tauri:** gunakan `-j2` untuk kerja harian atau saat aplikasi lain aktif. Gunakan `-j4` untuk clean build khusus jika headroom commit cukup. `-j8` dan `auto` menyelesaikan pilot lebih cepat, tetapi tidak diulang tiga kali dan sisa commit sempat turun ke 608/1.630 MiB.
- **Pengaturan proyek:** profil dev penuh, profil release, default Cargo, lockfile, dan linker tidak diganti. `sccache` tidak dipasang global. Perubahan produksi di batch ini hanya melengkapi invalidation ikon Windows.

## Reproduksi dan data mentah

```bash
export GENESIS_BENCH_GIT='C:/Program Files/Git/cmd/git.exe'
python -B scripts/measure-compile.py compile-headless-repeat headless
python -B scripts/measure-compile.py compile-ab-repeat ab
python -B scripts/measure-compile.py compile-desktop-repeat desktop
# Jika baseline desktop terhenti karena timeout, lanjutkan pada target yang sama:
python -B scripts/measure-compile.py compile-desktop-repeat desktop-resume
python -B scripts/measure-compile.py compile-desktop-repeat desktop-capabilities
python -B scripts/measure-compile.py compile-dev-debug-repeat dev-debug --base c95b827
python -B scripts/measure-compile.py compile-desktop-clean-repeat desktop-long --base c95b827
python -B scripts/summarize-compile.py .genesis-local/tmp/compile-headless-repeat .genesis-local/tmp/compile-ab-repeat .genesis-local/tmp/compile-desktop-repeat .genesis-local/tmp/compile-dev-debug-repeat .genesis-local/tmp/compile-desktop-clean-repeat

# Bandingkan job count dari baseline 24e5749, satu matriks pada satu waktu:
python -B scripts/measure-cargo-jobs.py jobs-headless --scope headless --clean-repeats 3 --warm-repeats 1
python -B scripts/measure-cargo-jobs.py jobs-desktop --scope desktop --clean-repeats 1 --warm-repeats 3
python -B scripts/measure-cargo-jobs.py jobs-desktop-confirm --scope desktop --jobs 4 2 --clean-repeats 2 --warm-repeats 0
python -B scripts/summarize-cargo-jobs.py .genesis-local/tmp/jobs-headless .genesis-local/tmp/jobs-desktop .genesis-local/tmp/jobs-desktop-confirm
python -B scripts/measure-sccache.py sccache-ab --sccache .genesis-local/tmp/sccache-v0.20.1-audit/sccache.exe --jobs 4
python -B scripts/verify-tauri-invalidation.py .genesis-local/tmp/jobs-desktop --jobs 4 --variant baseline
python -B scripts/verify-tauri-invalidation.py .genesis-local/tmp/jobs-desktop --jobs 4 --variant candidate
```

Harness mencatat argv Cargo per sampel, versi alat, wall time ns, Cargo HTML `UNIT_DATA`, dan durasi clang. Checkout bersih terpisah dibuat pada `c578304`. Baseline memakai `cargo +stable-x86_64-pc-windows-gnullvm build --locked --offline -j1 --target-dir <target> --timings -vv --workspace`; uji A/B memakai `-p genesis-cli`, dan desktop memakai `--manifest-path desktop/app/src-tauri/Cargo.toml`. Uji NVRTC dapat dijalankan dengan `python -B scripts/measure-nvrtc.py <path-ke-nvrtc64_120_0.dll>`.

Data asli: `.genesis-local/tmp/compile-{headless,ab,desktop}-c578304-02/`, `.genesis-local/tmp/compile-debug-c95b827/`, dan `.genesis-local/tmp/compile-desktop-clean-c95b827/`. `timings.jsonl` berisi waktu dan argv; `*.html` berisi timeline; `*.link.tsv` berisi waktu clang; `nvrtc-validation.jsonl` berisi sampel dan hash; `tauri-acl-parity.json` berisi hash izin sebelum/sesudah. Label lama `desktop-check-warm` berarti check pertama setelah build, bukan check tanpa perubahan. Uji Windows pada binari `c95b827` lulus untuk Step, Play, Pause, resize child window, pembatalan job, dan pemulihan checkpoint.

Delapan worker audit awal dan dua reviewer lanjutan selesai. Seluruhnya berada di tingkat pertama. Pekerjaan Phase 1 dilanjutkan pada draf launcher secara terpisah tanpa build berat yang bertabrakan dengan pengukuran.

Lima worker paralelisme dan satu reviewer launcher di `deleg_747a0204` selesai tanpa build paralel dengan matriks; tidak ada nesting yang teramati. Data paralelisme ada di `.genesis-local/tmp/cargo-jobs-headless-24e5749/`, `cargo-jobs-desktop-24e5749/`, `cargo-jobs-desktop-confirm-24e5749/`, dan `cargo-sccache{,-repeat2,-repeat3}-24e5749/`. `results.jsonl` menyimpan argv dan statistik; `samples.jsonl` per kasus menyimpan pembacaan host; `cargo-timing.html` memuat timeline; statistik cache disimpan per percobaan. Perbaikan ikon diuji setelah pengukuran utama, dari target yang sama, sebagai percobaan invalidation terpisah. Arsip `GENESIS_compile_audit_parallel_24e5749.zip` memuat laporan, data pengukuran baru dan skrip reproduksi; tidak memuat binari atau cache build.
