# S1 · GPU Stack (`Tesla T4` — Colab)

Thông số môi trường GPU được ghi nhận từ [`results/env.json`](../../results/env.json) và trường `fingerprint` trong [`results/s1/bench_baseline.json`](../../results/s1/bench_baseline.json):

## 1. Sơ đồ chuỗi từ phần cứng đến framework

```mermaid
flowchart TB
  App["Ứng dụng / Pipeline<br/>lab/s1/pipeline.py (ResNet-18, AMP FP16, channels_last)"]
  FW["Framework · PyTorch 2.14.1+cu130<br/>Python 3.13.16 · cuda_available: true"]
  Lib["Thư viện tính toán · cuDNN 92800 (9.28.0)<br/>Kernel tích chập & Tensor Core FP16"]
  RT["CUDA Runtime · CUDA 13.0<br/>Cấp phát VRAM, launch kernel, đồng bộ stream"]
  Drv["NVIDIA Kernel Driver · 580.82.07<br/>Giao tiếp OS ↔ GPU, CUDA Driver API"]
  HW["Phần cứng · NVIDIA Tesla T4 (15360 MiB VRAM, sm_75 / Turing)<br/>Host: x86_64 · Linux 6.6.159+ · 2 vCPU"]

  App --> FW --> Lib --> RT --> Drv --> HW
```

## 2. Chi tiết từng tầng và vai trò

| Tầng | Giá trị đo được | Vai trò |
|---|---|---|
| **Phần cứng GPU** | `Tesla T4`, `15360 MiB` VRAM, Compute Capability `[7, 5]` (`sm_75`) | Kiến trúc Turing; có Tensor Core hỗ trợ tăng tốc FP16 (không có Tensor Core cho BF16). |
| **Host & OS** | `x86_64`, `Linux 6.6.159+`, `2` CPU cores | Chuẩn bị batch dữ liệu và điều phối nạp dữ liệu qua PCIe vào GPU; chỉ có 2 vCPU nên `NUM_WORKERS` lớn (ví dụ 8) dễ gây nghẽn/overhead. |
| **GPU Driver (`nvidia-smi`)** | `580.82.07` | Trình điều khiển kernel của NVIDIA; giao tiếp trực tiếp phần cứng GPU và cung cấp CUDA Driver API, quyết định phiên bản CUDA tối đa được hỗ trợ. |
| **CUDA Runtime (`torch_cuda`)** | `13.0` (`torch_hip: null`) | Runtime CUDA đóng gói cùng PyTorch để quản lý stream, cấp phát bộ nhớ GPU, truyền host↔device và khởi chạy kernel. |
| **cuDNN (`cudnn`)** | `92800` | Thư viện chuyên dụng cho deep learning, cung cấp kernel tối ưu cho Conv2d/BatchNorm (đặc biệt hiệu quả khi kết hợp FP16 và `channels_last`). |
| **Framework (`torch`)** | `2.14.1+cu130` (trên Python `3.13.16`) | Cung cấp tensor GPU, autograd, `DataLoader`, `torch.amp.autocast("cuda", dtype=torch.float16)` và `GradScaler`. |

---

## 3. Trả lời câu hỏi lý thuyết

### Câu 1: Một wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ sẽ báo lỗi gì, và lỗi đó nằm ở tầng nào?
- **Tầng xảy ra lỗi:** Lỗi nằm ở **tầng giao tiếp giữa CUDA Runtime (đi kèm wheel PyTorch) và NVIDIA Kernel Driver** của hệ điều hành (Driver API trên máy quá cũ so với yêu cầu tối thiểu của CUDA Runtime mà wheel đang dùng).
- **Lỗi báo ra:** Khi PyTorch khởi tạo CUDA context (`torch.cuda.init()` hoặc chuyển tensor/model sang `.to("cuda")`), CUDA trả về mã lỗi **`cudaErrorInsufficientDriver`** kèm thông báo dạng:
  > `RuntimeError: CUDA driver version is insufficient for CUDA runtime version`
  (hoặc `torch.cuda.is_available()` trả về `False` với cảnh báo driver quá cũ).

### Câu 2: Một image chỉ build cho `sm_90` chạy trên GPU của bạn sẽ ra sao?
- **Đối chiếu phần cứng:** GPU của mình là **Tesla T4** có compute capability **`sm_75`** (kiến trúc Turing), thấp hơn **`sm_90`** (kiến trúc Hopper, ví dụ H100).
- **Kết quả khi chạy:** Nếu image/binary chỉ biên dịch mã máy (SASS) riêng cho `sm_90` (không kèm mã `sm_75` hay PTX tương thích ngược để JIT compile), nhân GPU `sm_75` sẽ không thực thi được các kernel biên dịch cho `sm_90`. Khi gọi phép toán trên GPU, tiến trình sẽ thất bại ở **tầng thực thi kernel CUDA** với lỗi:
  > `RuntimeError: CUDA error: no kernel image is available for execution on the device` (`cudaErrorNoKernelImageForDevice`)
  (PyTorch cũng có thể in cảnh báo compute capability không được hỗ trợ trước khi văng lỗi).
