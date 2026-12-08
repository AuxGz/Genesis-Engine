# Protokol kontrol lokal GENESIS

Dokumen ini mencatat protokol yang ada pada `a96d0802e2e9464f44b771b6fc71e381b2d65c61` dan menetapkan batas kompatibilitas untuk prototipe Go P0. Implementasi v1 tetap menjadi sumber kebenaran. [AGENT_API.md](AGENT_API.md) mendefinisikan kontrak alat yang dituju; daftar di sana tidak membuktikan bahwa setiap alat sudah tersedia. GPU interop tidak menggunakan protokol kontrol ini.

## Keputusan P0

Pertahankan TCP IPv4 loopback terautentikasi dan JSON v1. Jalur tersebut sudah dipakai Rust CLI. Go dapat menggunakan socket, HMAC-SHA256, dan JSON tanpa mengganti daemon atau menambah format serialisasi. Prototipe hanya menambah **List** dan **Status** melalui jalur yang sama. Tidak ada perubahan format di sisi Rust untuk P0.

| Alternatif | Manfaat | Biaya atau batas saat ini |
|---|---|---|
| TCP loopback + JSON yang ada | Kedua bahasa dapat memakai pustaka standar; pembandingan langsung dengan Rust CLI | Harus menjaga credential lokal, framing, timeout, pembatas jaringan, dan versi; bukan endpoint remote |
| Windows named pipe | Identitas/ACL OS dapat ditetapkan pada endpoint; tidak memakai port TCP | Memerlukan implementasi dan uji lifecycle di kedua bahasa dan tidak setara pada Linux; belum ada perbandingan kinerja |
| Protobuf atau format biner baru | Schema generator dan potensi penghematan ukuran | Mengubah kedua ujung, format on-wire, dan migrasi. Belum ada hasil yang menunjukkan JSON kontrol berfrekuensi rendah menjadi bottleneck |

Keputusan ini tidak memberikan hak untuk membuat listener publik, membuka tunnel, atau mengganti autentikasi. Pertimbangkan format/transport baru hanya setelah ada kebutuhan terukur serta uji kompatibilitas dan rollback. Jangan memperkenalkan gRPC untuk P0.

## Framing yang sudah ada

`crates/genesis-cli/src/transport.rs` menentukan **versi transport 1**, maksimum frame **1 MiB**, nonce dan tag masing-masing **32 byte**, serta timeout I/O Rust **5 detik**. Ukuran frame adalah `u32` big-endian dan menghitung byte payload saja. Ukuran nol dan lebih dari 1 MiB ditolak. Satu sambungan membawa satu request dan satu response, tanpa multiplexing.

1. Server mengirim nonce acak `S`.
2. Client membuat nonce acak `C` dan mengirim byte versi, `C`, tag challenge, ukuran dan byte JSON request, lalu tag request.
3. Server memeriksa versi, tag, panjang, dan JSON sebelum meneruskan request. Pada kegagalan autentikasi/framing, koneksi ditutup tanpa memanggil handler.
4. Server mengirim ukuran dan byte JSON response, diikuti tag response. Client memeriksa tag sebelum mendekode hasil sebagai hasil tepercaya.

Bahan HMAC berikut dikonkatenasi sebagai byte; `V` adalah byte `1`, dan `Q`/`R` adalah byte persis payload request/response di sambungan. Jangan memasukkan JSON yang diserialisasi ulang ke perhitungan tag.

| Tag | Bahan HMAC-SHA256 |
|---|---|
| Challenge | `genesis-transport-v1/server-challenge` + `V` + `S` + `C` |
| Request | `genesis-transport-v1/request` + `V` + `S` + `C` + `Q` |
| Response | `genesis-transport-v1/response` + `V` + `S` + `C` + `Q` + `R` |

Tag memberi autentikasi dan integritas, bukan enkripsi atau otorisasi per alat. Rust daemon menggunakan `127.0.0.1` dan port nonnol untuk alamat CLI yang diterima. Target P0 juga terbatas pada alamat tersebut. `crates/genesis-cli/src/daemon.rs` membatasi handler aktif, menerapkan antrian pemilik, dan dapat mengembalikan `BUSY`. Go tidak berwenang membuat salinan status mutable.

## Credential Windows dan batas kepercayaan

Rust membuat/membaca `%LOCALAPPDATA%/Genesis-Local-<port>/daemon.credential.dpapi`. `experiments/ipc-auth/src/windows.rs` membuka direktori dan file tanpa mengikuti reparse point di komponen akhir, memeriksa pemilik saat ini dan DACL terbatas yang sesuai, membatasi pembacaan file, dan mendekripsi 32 byte melalui DPAPI. Memanggil DPAPI saja bukan kesetaraan kebijakan. Jangan menerima file yang lebih longgar, hardcode key, atau menyediakan key melalui args/stdout/log. Sebelum produksi, uji credential Go terhadap fixture Rust valid dan kasus DACL yang diperlebar/file reparse, tanpa mencetak rahasia. P0 tidak memperluas dukungan ke WSL/Linux; akses tidak boleh diasumsikan dari loopback saja.

Credential v1 adalah hak akses lokal untuk berkomunikasi dengan daemon, **bukan credential read-only**. Pembatasan List/Status berada pada permukaan perintah Go. `actor` adalah label audit, bukan identitas yang dibuktikan secara independen oleh skema v1. MCP hanya boleh meneruskan daftar perintah yang diizinkan dan tidak pernah mengungkap credential, raw GPU handle/pointer, shell, atau path checkpoint arbitrer.

## JSON v1 yang digunakan P0

Schema JSON memiliki versi `1` yang terpisah dari byte versi transport. `crates/genesis-core/src/command.rs` mendefinisikan DTO bertipe dan `session::Owner::apply` menangani perintah bertipe pada Rust.

| Operasi | Request |
|---|---|
| List | `{"schema_version":1,"request_id":"r1","command":{"type":"list","limit":100}}` |
| Status | `{"schema_version":1,"request_id":"r2","session_id":"s1","command":{"type":"status"}}` |

Contoh di atas menggambarkan bentuk, bukan keluaran pengujian. `limit` boleh dihilangkan; jangan melebihi `MAX_LIST_LIMIT` (100). Cursor tetap opak bagi client dan diteruskan bila fitur dipakai. Gunakan ID request unik; korelasikan ID dan versi respons. Tick adalah string desimal, sehingga tidak dibulatkan melalui `float64`. Revisi JSON merupakan integer terbatas (`SAFE_REVISION_MAX` di core). `ok:false` membawa `error.code`; jangan mengarang bidang tick/revisi saat server tidak mengirimnya. Status dan List adalah observasi state committed, bukan snapshot posisi massal.

### Belum ditambahkan oleh P0

- Capability discovery yang mengiklankan operasi berdasarkan runtime. Versi envelope v1 bukan bukti adanya discovery endpoint. Saat ini hanya List/Status yang termasuk allowlist prototipe.
- Mutasi Go/MCP, izin per actor, idempotency store, dan negosiasi format. Sebelum menambahkan mutasi, gunakan expected revision, status committed setelah error, timeout/cancel eksplisit, dan uji retry. Kehilangan respons bukan bukti operasi dibatalkan.
- Metadata resource GPU, batas resize, dan mekanisme handle lintas-proses untuk presentasi. Pipe metadata Rust yang opsional bukan wire format Go v1 dan bukan jalur render produksi.

## Gerbang kompatibilitas

- Uji ukuran frame, tag, versi, deadline, korelasi ID, dan error kode; kegagalan tidak boleh dianggap hasil kosong.
- Jalankan daemon Rust build yang dipin, dengan profil sementara dan port unik. Buat satu sesi CUDA melalui Rust CLI, bandingkan List/Status Go dengan CLI, lalu jalankan Step melalui CLI dan periksa tick/revisi yang sama melalui Go. Go tidak boleh mengubah tick/revisi. Akhiri hanya daemon dan sesi fixture.
- Jangan ubah `main`, jalur build Rust, atau adapter MCP yang ada ketika prototipe belum lulus. Rollback P0 cukup berhenti memakai client Go; Rust CLI dan daemon tetap bekerja melalui protokol yang sama.

Status eksekusi dan batas bukti dicatat terpisah dalam [STATUS.md](STATUS.md).
