# S1 · OPTIMISE — ResNet-18 trên `Tesla T4` (Colab, 2 vCPU)

Nguồn số: `results/s1/bench_<tag>.json` (raw), `results/s1/profile_baseline_summary.json`, bảng `python run.py s1 report`. Lượt được export: **`channels_last`** → [`results/s1.json`](../../results/s1.json).
Mỗi tag = **một** thay đổi, một commit (xem `git log -- lab/s1/pipeline.py`).

## Bảng tổng hợp

| Tag (commit) | Thay đổi | Train img/s | Epoch (s) | Infer img/s | p50 / p95 (ms/batch) | Cold (s) | Agreement | Loss tail |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline` (3a264d0) | starter | 718 (1.00×) | 13.93 | 1 614 (1.00×) | 3.58 / 5.16 (b=16) | 0.202 | 1.0000 | 1.908 |
| `batch` (979ba1c) | train 16→64, infer 16→256 | 1 425 (1.98×) | 7.02 | 1 801 (1.12×) | 28.39 / 29.71 | 0.315 | 1.0000 | 1.654 |
| `gpu-prep` (2f16073) | uint8 batch, resize+normalize trên GPU | 1 843 (2.57×) | 5.42 | 9 691 (6.00×) | 24.32 / 25.22 | 0.201 | 0.9950 | 1.645 |
| `amp` (a7597c1) | fp16 autocast + GradScaler | 3 037 (4.23×) | 3.29 | 23 839 (14.77×) | 8.36 / 9.34 | 0.210 | 0.9985 | 1.695 |
| **`channels_last`** (d567e8e) | model + input NHWC | **3 541 (4.93×)** | **2.82** | **24 188 (14.99×)** | 8.49 / **8.93** | 0.226 | 0.9985 | 1.695 |
| `workers8` (76ed226, revert 1832511) | `NUM_WORKERS` 0→8 | 2 949 (4.11×) | 3.39 | 5 754 (3.57×) | 7.56 / 12.69 | 0.412 | 0.9985 | 1.695 |

Speed-up so với baseline của lượt export: **inference 14.99×, train 4.93×**, agreement 99.85 % (≥ 98 %), loss tail 1.695 < 1.908 (không tệ hơn).

---

## 0. Chẩn đoán baseline (trước khi sửa)

Profile `baseline`: **data_wait = 6.35 ms**, **compute = 17.59 ms** mỗi step (batch 16).
- 625 step × (6.35 + 17.59) ms ≈ 14.96 s, khớp `epoch_s` = 13.93 s → profile nhất quán với bench.
- Mỗi step chỉ 16 ảnh 64×64 trên GPU 15 GB → GPU gần như rảnh, thời gian "compute" phần lớn là overhead launch kernel + `loss.item()` đồng bộ mỗi step, không phải FLOPs.
- Inference: per-batch model chỉ 3.58 ms / 16 ảnh (≈ 4 470 img/s nếu chỉ tính GPU) nhưng throughput thực đo 1 614 img/s → **~64 % thời gian nằm ngoài GPU**, tức CPU làm `PIL.resize` + `ToTensor` + `Normalize` từng ảnh trên 2 vCPU.

Kết luận: hai nút thắt — (1) batch quá nhỏ (GPU under-utilised), (2) tiền xử lý từng ảnh trên CPU. Sửa (1) trước vì rẻ nhất.

## 1. `batch` — nút thắt: GPU bị bỏ đói vì batch 16

- **Đổi:** `BATCH_SIZE` 16→64, `INFER_BATCH` 16→256.
- **Trước → sau:** train 718 → 1 425 img/s (1.98×), epoch 13.93 → 7.02 s; infer 1 614 → 1 801 img/s (chỉ 1.12×).
- **Vì sao:** số step train giảm 625 → 157, mỗi step amortize được overhead launch + `.item()` cho nhiều ảnh hơn → train gần ×2.
  Inference gần như không nhanh hơn — **đây là dấu hiệu nút thắt đã chuyển sang CPU**: model chạy 256 ảnh trong 28.4 ms (≈ 9 000 img/s), nhưng tổng chỉ 1 801 img/s → ~80 % thời gian là CPU chuẩn bị ảnh.
- **Đánh đổi:** p95 latency mỗi batch tăng 5.16 → 29.71 ms (batch lớn hơn 16×). Throughput tăng thì latency một request tăng.

## 2. `gpu-prep` — nút thắt: tiền xử lý PIL trên 2 vCPU

- **Đổi:** `Dataset` trả nguyên batch `uint8` 32×32 (slice một lần bằng `BatchSampler`, `batch_size=None`); `ParcelNet.forward` làm `permute → float → interpolate(64×64, bilinear) → round/clamp → normalize` **trên GPU**. Dữ liệu qua PCIe là uint8 32×32 thay vì float32 64×64 → nhỏ hơn 16×.
- **Trước → sau:** infer 1 801 → 9 691 img/s (5.4×); train 1 425 → 1 843 img/s (1.29×), epoch 7.02 → 5.42 s.
- **Agreement 0.9950** (vẫn ≥ 0.98): bilinear của `F.interpolate` khác PIL ở vài pixel biên, đã thêm `round_().clamp_(0,255)` để mô phỏng PIL trả uint8.
- **Sau bước này:** per-batch 24.3 ms / 256 ảnh ≈ 0.095 ms/ảnh ≈ 1/9 691 s → thời gian inference gần như toàn bộ là GPU compute → nút thắt tiếp theo là **compute fp32**.

## 3. `amp` — nút thắt: compute fp32 không dùng Tensor Core

- **Đổi:** train dùng `torch.autocast("cuda", dtype=float16)` + `GradScaler`; inference bọc autocast fp16. Phần tiền xử lý giữ fp32 (autocast disabled) để không làm lệch agreement. Không dùng bf16 vì T4 (sm_75) không có Tensor Core bf16.
- **Trước → sau:** per-batch infer 24.32 → 8.36 ms (2.9×); infer 9 691 → 23 839 img/s (2.46×); train 1 843 → 3 037 img/s (1.65×).
- **Correctness:** agreement 0.9985, loss tail 1.645 → 1.695 (dao động nhẹ do số học fp16, vẫn tốt hơn baseline 1.908).
- Train tăng ít hơn infer vì backward + optimizer step (SGD fp32 master weights) + `.item()` mỗi step vẫn còn.

## 4. `channels_last` — nút thắt: layout NCHW buộc cuDNN chèn transpose cho kernel fp16

- **Đổi:** model `.to(memory_format=torch.channels_last)`, input `.contiguous(memory_format=channels_last)` sau tiền xử lý.
- **Trước → sau:** train 3 037 → 3 541 img/s (+16.6 %), epoch 3.29 → 2.82 s; infer 23 839 → 24 188 img/s (+1.5 %, trong mức nhiễu), p95 9.34 → 8.93 ms.
- **Vì sao:** Tensor Core fp16 của cuDNN chạy native trên NHWC; với NCHW cuDNN phải transpose trước/sau mỗi conv. Train có lợi nhiều hơn vì backward có gấp đôi số conv. Chỉ có lợi **sau** khi đã bật fp16 (đúng gợi ý lớp 3).
- → Lượt này tốt nhất cả train lẫn infer → **export**.

## 5. `workers8` — thay đổi KHÔNG giúp gì (giữ lại để giải thích)

- **Giả thuyết:** thêm 8 DataLoader worker để nạp dữ liệu song song.
- **Trước → sau (so với `channels_last`):** train 3 541 → 2 949 img/s (**−17 %**); infer 24 188 → 5 754 img/s (**−76 %**); p95 8.93 → 12.69 ms; cold start 0.226 → 0.412 s.
- **Vì sao chậm hơn:**
  1. Sau `gpu-prep` việc của DataLoader chỉ còn **slice một tensor uint8 có sẵn trong RAM** (micro-giây) → không còn gì đáng để song song hóa. Profile baseline cho thấy data_wait là nút thắt khi còn PIL; sau gpu-prep nút thắt đó đã biến mất.
  2. Máy Colab có **2 vCPU** (`cpu_count: 2` trong fingerprint); 8 worker process tranh CPU với main process đang launch kernel CUDA.
  3. Mỗi worker phải khởi động process và gửi batch qua IPC/shared memory (pickle) → thêm độ trễ. Inference chỉ có 40 batch nên chi phí khởi động worker (batch đầu 12.69 ms, cold 0.41 s) không được amortize → throughput sụt mạnh nhất.
- **Hành động:** revert về `NUM_WORKERS = 0` (commit 1832511). Bài học: thêm worker chỉ giúp khi nút thắt là CPU-side data prep **và** còn core rảnh.

---

## Còn có thể thử (chưa đo)

- Bỏ `loss.item()` mỗi step (gom loss trên GPU, `.item()` một lần cuối) → bớt một sync CPU↔GPU/step.
- `pin_memory` + `non_blocking=True`: dữ liệu giờ chỉ ~3 KB/ảnh uint8 nên lợi ích dự kiến nhỏ.
- `torch.compile`: có thể tăng throughput steady-state nhưng **tăng cold start** (compile hàng chục giây) — đánh đổi quan trọng cho autoscale ở ② và ③; `T_cold` hiện tại = 0.226 s.

## Số dùng cho ② / ③

Từ [`results/s1.json`](../../results/s1.json): `X_gpu` = **24 188 img/s** (batch 256), p50 8.49 ms, p95 8.93 ms mỗi batch, `T_cold` = **0.226 s** (chỉ gồm load model + warm-up trên GPU đã sẵn; chưa gồm pull image/khởi động container).
