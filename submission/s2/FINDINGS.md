# S2 · FINDINGS — cụm worker trên laptop

Máy: `Linux 7.0.0-44-generic`, 14 CPU, Python 3.14.4 (bản có GIL) — [`results/local.json`](../../results/local.json).
Dự đoán: [`predictions.yaml`](predictions.yaml), commit **trước** matrix (xem `git log -- submission/s2/predictions.yaml`; `predictions_sha` = `3ee478356861de75` được ghi trong `matrix.json`).
Số đo: [`results/s2.json`](../../results/s2.json) (export từ `results/s2/matrix.json`, `scale_w1_processes.json`, `shard.json`, `autoscale_cpu_sim.json`, `autoscale_queue_sim.json`).

## 1. Dự đoán vs đo (n = 8 worker, speed-up so với tuần tự)

| Ô | Dự đoán | Đo | Thời gian (s) | Đúng/Sai |
|---|---:|---:|---:|---|
| w1 threads | 1.0× | **0.37×** | 3.24 (seq 1.20) | sai — chậm hơn cả tuần tự |
| w1 processes | 6.0× | 5.03× | 0.24 | gần đúng |
| w1 async | 1.0× | 1.15× | 1.04 | đúng (khác biệt nằm trong nhiễu) |
| w2 threads | 5.0× | 3.02× | 0.23 (seq 0.70) | sai — đoán cao |
| w2 processes | 5.5× | **2.45×** | 0.28 | sai — đoán cao |
| w2 async | 1.0× | 0.87× | 0.80 | đúng |
| w3 threads | 7.5× | 7.61× | 0.77 (seq 5.89) | đúng |
| w3 processes | 5.0× | **7.14×** | 0.82 | sai — đoán thấp |
| w3 async | 7.8× | 7.83× | 0.75 | đúng |

### Giải thích các ô sai

- **w1 threads 0.37× (đoán 1.0×):** W1 là vòng lặp Python thuần, giữ GIL. 8 thread không chạy song song mà còn **tranh nhau GIL**: cứ mỗi `sys.getswitchinterval()` (5 ms) interpreter buộc nhả GIL, các thread đánh thức nhau qua mutex/condvar, cache CPU bị xóa khi thread nhảy core → tổng thời gian 3.24 s so với 1.20 s tuần tự. Mình chỉ nghĩ "GIL = không nhanh hơn", không tính **chi phí tranh chấp** GIL.
- **w2 threads 3.02× / processes 2.45× (đoán 5.0× / 5.5×):** `hashlib` nhả GIL nên song song được, nhưng tổng việc chỉ 0.70 s. Với process, chi phí `spawn` (khởi động interpreter mới + import module + pickle tham số/kết quả) cỡ 0.1–0.2 s là **một phần đáng kể** của 0.28 s → process chậm hơn thread. Ngoài ra sha256 trên 1 MB block đọc bộ nhớ liên tục, 8 luồng cùng lúc chia băng thông bộ nhớ → không đạt 8×.
- **w3 processes 7.14× (đoán 5.0×):** mình đánh giá quá cao chi phí spawn. W3 tuần tự kéo dài 5.89 s (mỗi call 60 ms), nên vài trăm ms khởi động process được amortize; khi đã chạy, mỗi process đều chỉ chờ socket nên overlap gần như hoàn hảo. Threads/async vẫn nhỉnh hơn (7.61× / 7.83×) vì không có chi phí spawn.
- **w2 async 0.87×:** coroutine không có điểm `await` bên trong hash → chạy tuần tự trên event loop, thêm overhead lập lịch → chậm hơn tuần tự một chút. W3 async đạt gần 8× vì giới hạn `asyncio.Semaphore(n=8)` cho 8 request đang bay cùng lúc.

**Kết luận chọn executor:** Python thuần → processes; thư viện C nhả GIL + việc nhỏ → threads (rẻ hơn spawn); IO → async (rẻ nhất, cùng hiệu quả với threads).

## 2. Amdahl cho W1 processes

`python run.py s2 scale --w w1 --mode processes --ns 1,2,4,8`:

| n | thời gian (s) | S(n) | hiệu suất S/n |
|---:|---:|---:|---:|
| 1 | 1.93 | 1.00 | 100 % |
| 2 | 1.15 | 1.68 | 84 % |
| 4 | 0.65 | 2.97 | 74 % |
| 8 | 0.44 | 4.41 | 55 % |

Fit bình phương tối thiểu `S(n) = 1 / (s + (1−s)/n)` trên cả 4 điểm → **s ≈ 0.117** (từng điểm: n=2 → 0.19, n=4 → 0.116, n=8 → 0.116). Mô hình cho S(8) = 4.40, khớp 4.41 đo được.

Ý nghĩa:
- ~**11.7 %** thời gian ở n=1 là phần không song song được. Viết `T(n) = a + b/n` với T(1)=1.93, T(8)=0.44 → **a ≈ 0.22 s** phần cố định: spawn pool, import lại module trong process con, pickle task/kết quả, gom kết quả theo thứ tự.
- Trần lý thuyết `1/s ≈ 8.6×` dù có bao nhiêu core — thêm worker sau 8 gần như vô ích với lượng việc này.
- Lưu ý: `scale` n=1 (1.93 s) chậm hơn tuần tự in-process của matrix (1.20 s) vì n=1 vẫn trả chi phí spawn; do đó speed-up matrix (5.03×, chia cho 1.20 s) khác speed-up scale (4.41×, chia cho 1.93 s).
- Muốn giảm `s`: giữ pool sống lâu (spawn một lần), gửi task theo lô (`chunksize`), hoặc tăng lượng việc mỗi task.

## 3. Shard

`results/s2/shard.json`: 6 000 kiện, 4 process → processed_once **6 000**, duplicates **0**, missing **0**, per-worker 1535/1474/1464/1527, **imbalance 1.02×** (≤ 1.25).
Hai lỗi đã sửa: (1) `hash()` của Python bị salt ngẫu nhiên theo process (PYTHONHASHSEED) → mỗi process tính shard khác nhau → trùng/mất; đổi sang `zlib.crc32`, cho cùng kết quả ở mọi process. (2) Khóa chia là mã kho (`HCM`…) → kho HCM (~45 % kiện) dồn vào một worker; đổi khóa thành toàn bộ id kiện (duy nhất) để phân tán đều.

## 4. Policy A (CPU, kiểu HPA) vs B (queue)

Cùng trace seed **1631**, cùng `T_cold` = 0.226 s (từ ① `results/s1.json`), 2 700 task:

| | A · `cpu` | B · `queue` |
|---|---:|---:|
| p95 thời gian chờ | **253 s** | **3 s** |
| tỉ lệ vi phạm SLO 2 s | 96.9 % | 5.3 % |
| worker-giây | 340 | 400 |
| giây chờ quá SLO | 346 476 | 148 |
| **cost** = worker-s + 0.2 × late-s | **69 635.2** | **429.6** |
| số lần đổi quy mô | 0 | 12 |
| worker ready tối đa | 1 | 16 |
| hàng đợi dài nhất | 2 085 | 232 |
| thời gian xong trace | 340 s | 90 s |

- **Vì sao A thất bại:** việc của worker là IO-bound nên CPU của worker ready **không vượt 0.15** dù hàng đợi lên 2 085. Với target 0.60, HPA tính `ceil(1 × 0.15/0.60) = 1` → không bao giờ scale-up (0 lần đổi), một worker gánh cả trace trong 340 s. CPU không phản ánh việc đang chờ.
- **Vì sao B tốt hơn:** B ước lượng tốc độ đến λ từ `running` + độ tăng hàng đợi, rồi muốn `ceil(1.1·λ/capacity + waiting/(capacity·5 s))` worker: đủ để theo kịp tải với 10 % headroom **và** xả backlog trong một chu kỳ quyết định. Đây là tổng mục tiêu nên worker đang `starting` đã được tính (không đếm hai lần). Scale-down chỉ xuống mức cao nhất của các khuyến nghị trong `cold_s` giây gần nhất để tránh trả cold start lại.
- **Đánh đổi:** B tốn thêm 60 worker-giây (+18 %) nhưng giảm 346 328 giây chờ quá SLO → cost thấp hơn **~162×**. Trên 6 seed công khai của grader, cost của B bằng ×0.49–×0.97 policy tham chiếu.
- **Giới hạn:** `T_cold` của mình chỉ 0.226 s nên cửa sổ chống dao động rất ngắn; grader dùng `T_cold` 10–40 s — khi đó cửa sổ `cold_s` dài hơn tự động giữ worker lâu hơn. Mình chưa chạy `--live`.
