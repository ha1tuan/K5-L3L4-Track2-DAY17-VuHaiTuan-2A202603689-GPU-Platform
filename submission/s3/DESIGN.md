# VoltWay · Gợi ý trạm sạc xe điện cho 200 000 tài xế

> Số liệu máy-đọc trong [`design.yaml`](design.yaml); manifest trong [`manifests/`](manifests/). Số đo dẫn từ [`results/s1.json`](../../results/s1.json) (①, Tesla T4) và [`results/s2.json`](../../results/s2.json) (②, laptop 14 core).
> Mọi số **không** có nguồn ①② là **giả định**, được đánh dấu *(GĐ)* và có kịch bản khi sai ở mục 9.

## 1. Ứng dụng và tải

**Người dùng:** tài xế xe điện (taxi công nghệ, xe cá nhân) ở TP.HCM và Hà Nội. Hôm nay app chạy trên máy mình cho một nhóm pilot ~2 000 tài xế; mục tiêu 100× = **200 000 tài xế**.

**Đường đi của một request** (`POST /recommend {lat, lon, soc, destination}`):

1. **gateway-orchestrator** nhận request, gọi song song (async): Redis trạng thái trạm (cổng trống, công suất, giá), API giao thông, routing engine lấy quãng đường còn lại.
2. **feature-builder** (Python thuần): lọc ~50 trạm ứng viên trong vùng xe với tới được với % pin hiện tại, tính đường vòng, năng lượng tới trạm, giờ đến dự kiến.
3. **station-ranker** (GPU): mô hình dự đoán thời gian chờ + điểm xếp hạng cho 50 trạm trong một batch.
4. Gateway cộng phạt "giữ chỗ mềm" (chống bầy đàn, mục 7), trả top-5.

**Tải** *(GĐ)*:

| Đại lượng | Giá trị | Lý do |
|---|---|---|
| λ peak | **600 req/s** | Giờ 17–19h ~20 % tài xế (40 000) đang lái với dẫn đường; app làm mới gợi ý mỗi 60–70 s + tìm chủ động → 40 000/67 ≈ 600 |
| λ trung bình | 75 req/s | 6.48 M req/ngày; đêm gần như 0 |
| peak / avg | **8** | Hai đỉnh sáng/chiều, đêm rất thấp |
| SLO p95 | **300 ms** | Gợi ý hiện trên màn hình dẫn đường; chậm hơn thì xe đã qua lối rẽ |

## 2. Nút thắt nằm ở đâu

| Bước | Loại | Bằng chứng |
|---|---|---|
| Gọi Redis/traffic/routing | **IO-bound** | ② W3: async 7.83× với 8 request đang bay, threads 7.61×, processes 7.14× nhưng tốn spawn → chọn **asyncio** |
| Lọc ứng viên, tính đường vòng | **CPU-bound, Python thuần** | ② W1: threads **0.37×** (GIL, còn chậm hơn tuần tự) → phải dùng **process**. Amdahl **s ≈ 0.117**: S(4) = 2.97 (74 %), S(8) = 4.41 (55 %) → mỗi pod **4 process**, scale ngang bằng thêm pod thay vì thêm process |
| Ranker | **GPU-bound** | ① T4: **X_gpu = 24 188 item/s** ở batch 256, p95 **8.93 ms**/batch; tiền xử lý đã chuyển lên GPU nên không còn nghẽn CPU (bài học `gpu-prep`, `workers8`) |

Giả định chi phí ranker *(GĐ)*: chấm điểm 1 trạm ≈ 1 ảnh ResNet-18 64×64 ở ① (mô hình ranker cỡ nhỏ, đây là ước lượng **bảo thủ**). 50 trạm/request → **X = 24 188 / 50 ≈ 483 req/s mỗi T4**. Việc đầu tiên khi triển khai thật là đo lại số này trên mô hình thật.

## 3. Sizing

Công thức: `replicas = ⌈λ·share / (X·ρ)⌉`, `L = λ·W`.

| Tầng | X (req/s/replica) | ρ | replicas peak | min | W (s) | L = λW | T_cold | Tín hiệu scale |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gateway-orchestrator | 150 | 0.7 | ⌈600/105⌉ = **6** | 2 | 0.200 | 120 | 5 s | concurrency |
| feature-builder | 148 | 0.7 | ⌈600/103.6⌉ = **6** | 1 | 0.025 | 15 | 8 s | queue_depth |
| station-ranker | 483 | 0.6 | ⌈600/289.8⌉ = **3** | 1 | 0.030 | 18 | 90 s | queue_depth |

- **gateway X = 150:** asyncio với `Semaphore(32)`, W = 0.2 s → 32/0.2 = 160 req/s lý thuyết × 98 % (hiệu suất async đo ở ②: 7.83/8) ≈ 157 → lấy 150.
- **feature X = 148:** 20 ms/request/process *(GĐ)* → 50 req/s × S(4) = 2.97 (đo ở ②) = 148.
- **ranker ρ = 0.6** thấp hơn hai tầng kia: tầng đắt nhất, cold start dài nhất, cần chỗ cho cửa sổ gom batch.
- **Ngân sách latency** p95: gateway IO ~80 ms + feature 25 ms + ranker 30 ms + mạng ≈ 150–200 ms < 300 ms.

**Headroom cold start (`λ·T_cold`):**
- Ở ① cold start chỉ **0.23 s** — đó là load model + warm-up trên GPU đã sẵn. Pod thật còn phải pull image (~3 GB) → **T_cold ≈ 90 s** *(GĐ, node đã có)*; bật node GPU mới thêm 3–5 phút.
- λ·T_cold = 600 × 90 = **54 000 request** đến trong lúc một pod ranker đang khởi động → không thể "đợi pod lên rồi tính". Hai biện pháp:
  1. **Scale theo lịch** trước đỉnh: 16:30 nâng min ranker lên 2.
  2. **Dự phòng một replica**: đột biến 3× trong 5 phút (ví dụ mưa lớn) → λ tăng ~4 req/s mỗi giây → sau 90 s thêm ~360 req/s ≈ 1.25 replica ranker ở ρ = 0.6. Vì vậy giờ cao điểm giữ 1 replica dư.
- Bài học ②: policy CPU (HPA) có **p95 chờ 253 s** vì việc IO không làm CPU tăng; policy hàng đợi chỉ **3 s**. Tầng gateway là IO-bound → **không** scale theo CPU.

## 4. Kiến trúc

```mermaid
flowchart LR
  App[App tài xế] --> LB[Ingress / LB]
  LB --> GW["gateway-orchestrator\nDeployment · asyncio · 2–6 pod\nscale: concurrency"]
  GW -->|async| R[(Redis\ntrạng thái trạm + giữ chỗ mềm)]
  GW -->|async| TR[Traffic / Routing API]
  GW --> FB["feature-builder\nDeployment · 4 process/pod · 1–6 pod\nscale: queue_depth"]
  FB --> Q[[hàng đợi batch]]
  Q --> RK["station-ranker\nDeployment · 1×T4/pod · 1–3 pod\nscale: KEDA queue_depth + lịch"]
  OCPP[Feed OCPP các hãng trạm sạc] --> ING["status-ingester\nDeployment (IO)"] --> R
  RK -.fallback CPU.-> GW
  subgraph Đêm
    TRAIN["retrain-waittime\nJob qua Kueue"] --> REG[(Model registry)]
  end
  REG --> RK
```

- **gateway** và **feature-builder**: Deployment CPU. Gateway scale theo **số request đang xử lý** (concurrency), feature-builder theo **độ sâu hàng đợi**. Không dùng CPU cho gateway vì nó chủ yếu chờ IO (② cho thấy CPU chỉ 0.15 khi hàng đợi 2 085 việc).
- **station-ranker**: Deployment GPU (có thể dùng KServe InferenceService; chọn Deployment để manifest đơn giản). Gom batch động, cửa sổ 10 ms hoặc 256 item. Scale bằng **KEDA** theo độ sâu hàng đợi + **lịch** trước đỉnh.
- **Ngoài đường request:** status-ingester (IO) cập nhật Redis; **Job** huấn luyện lại mô hình thời gian chờ mỗi đêm.

## 5. GPU

- **Loại:** **NVIDIA T4** (16 GB, Tensor Core fp16). Chính là GPU đo ở ①: fp16 + channels_last cho 15× so với baseline. Ranker nhỏ, không cần A100/H100; L4 là phương án kế tiếp nếu T4 khan.
- **Số lượng:** 1 (đêm) → 3 (đỉnh) cho serving; +1 T4 cho Job huấn luyện ban đêm.
- **Chia sẻ:** **dedicated** — 1 GPU/pod. T4 **không hỗ trợ MIG**. Time-slicing/MPS không đáng vì một ranker đã dùng ρ = 0.6 GPU ở đỉnh và cần p95 ổn định; ghép thêm workload làm p95 dao động.
- **Nhiều team:** team data-science dùng chung cụm để huấn luyện. **Kueue**: ClusterQueue `gpu-t4`, nominal quota serving 3 GPU (ưu tiên cao, không bị preempt), training 1 GPU + được **borrow** GPU serving rảnh ban đêm (0–6h serving chỉ cần 1).

## 6. Manifest

Trong [`manifests/`](manifests/):

| File | Nội dung |
|---|---|
| [`ranker-deployment.yaml`](manifests/ranker-deployment.yaml) | Deployment + Service cho ranker: `nvidia.com/gpu: 1`, readinessProbe `/ready` chỉ đạt sau khi model load + warm-up xong, startupProbe cho 90 s cold start, PodDisruptionBudget |
| [`ranker-keda.yaml`](manifests/ranker-keda.yaml) | KEDA ScaledObject: hàng đợi Prometheus + cron 16:30–20:00 giữ ≥ 2; scale-down chậm (300 s) để không trả cold start hai lần |
| [`gateway-deployment.yaml`](manifests/gateway-deployment.yaml) | Deployment + HPA gateway theo concurrency (metric custom), không theo CPU |

## 7. Khi nó hỏng

| # | Tình huống | Phát hiện | Phản ứng |
|---|---|---|---|
| 1 | **Trạng thái trạm cũ**: feed OCPP của một hãng trễ → gợi ý trạm đã kín | `station_status_age_seconds` p95 > 120 s theo hãng; tỉ lệ "đến nơi trạm bận" | Giảm điểm trạm dữ liệu cũ, gắn nhãn "chưa xác nhận", dùng dự báo độ trống |
| 2 | **Bầy đàn**: chiều mưa, nghìn xe pin yếu cùng được gợi ý một trạm | Số lượt top-1 / trạm / 15 phút vs số cổng; chờ thực tế > dự đoán 10 phút | Phạt "giữ chỗ mềm" trong ranker, rải sang trạm lân cận |
| 3 | **Mất node T4 giờ cao điểm** (spot bị thu hồi) | Hàng đợi ranker > 512 item; p95 > 300 ms; event Preempted | Giờ đỉnh giữ ≥ 2 replica on-demand; gateway chuyển sang ranker dự phòng CPU (khoảng cách + độ trống) |
| 4 | **Mô hình lệch** sau khi đổi giá / thêm trạm | MAE chờ dự đoán vs thực tế tăng > 30 % | Rollback mô hình, retrain qua Kueue |

Tình huống 3 là nơi bài học ② áp dụng trực tiếp: tín hiệu đúng là **hàng đợi**, và phải tính cả pod đang khởi động để không scale gấp đôi.

## 8. Chi phí

Giả định *(GĐ)*: VM 4 vCPU + 1 T4 on-demand **$0.53/giờ**; vCPU **$0.04/giờ**.

| | GPU-giờ/ngày | $/ngày GPU |
|---|---:|---:|
| Tối thiểu (1 replica cả ngày) | 24 | 12.7 |
| Cận trên (3 replica cả ngày) | 72 | 38.2 |
| **Lịch thực tế** (1 × 6h đêm, 2 × 14h, 3 × 4h đỉnh) | **46** | **24.4** |

CPU: trung bình ~15 vCPU × 24 h = 360 vCPU-giờ × 0.04 = $14.4/ngày.
Tổng ≈ $38.8/ngày ÷ 6.48 M request = **$0.006 / 1 000 request**.

**Phương án rẻ hơn: ranker chạy CPU (ONNX / LightGBM) ban đêm**
- Pod CPU 4 vCPU ($0.16/h) *(GĐ)* chấm được ~40 req/s. Hòa vốn: GPU rẻ hơn khi tải > 0.53/0.16 × 40 ≈ **132 req/s**.
- Từ 22h–6h tải < 30 req/s → chuyển ranker sang CPU tiết kiệm ~8 GPU-giờ/ngày (≈ $4/ngày, ~10 %).
- **Cái giá:** hai đường code mô hình phải giữ giống nhau (cần kiểm agreement như ở ①), p95 tăng ~50 ms, và lúc chuyển CPU → GPU buổi sáng phải trả 90 s cold start (nên làm theo lịch, không theo phản ứng).

Phương án khác: dùng spot T4 (rẻ ~60 %) **chỉ** cho replica thứ 3 → chấp nhận rủi ro tình huống 3.

## 9. Nếu giả định sai

| Giả định | Nếu sai | Ảnh hưởng |
|---|---|---|
| 50 trạm ứng viên / request | 200 trạm (vùng ngoại ô thưa, pin đầy) | X ranker còn 121 req/s → ⌈600/72.6⌉ = 9 T4; giải pháp: lọc trước bằng heuristic xuống 50 |
| λ peak = 600 | 2× (Tết, mưa lớn) | ranker 5, gateway 12, feature 12; KEDA max 6 ranker đã đủ |
| 20 ms Python / request | 60 ms | feature-builder 18 pod; ưu tiên viết lại phần hình học bằng numpy (thư viện C nhả GIL, ② W2) |
| T_cold 90 s | 5 phút (phải bật node mới) | giữ thêm node GPU ấm giờ đỉnh, hoặc image nhỏ hơn + model cache trên node |
