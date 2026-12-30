# Hướng dẫn Cài đặt Môi trường, Đóng gói & Triển khai AI Server (PBL6)

Tài liệu này hướng dẫn từng bước để:
1. Chạy AI Server trên **Google Colab GPU** và nối HTTP tới Backend ở máy khác (khuyên dùng ngay bây giờ).
2. Cài đặt môi trường chạy **Local** (Windows / Ubuntu) để phát triển & kiểm thử.
3. Đóng gói & triển khai bằng **Docker** (`deploy/Dockerfile`, `deploy/docker-compose.yml`).
4. **Thay thế / nâng cấp phiên bản model mới (v2, v3, Grad-CAM)** mà không phải sửa Backend hay API.
5. Tài liệu **Hợp đồng HTTP & JSON** để gửi cho người đảm nhận Backend.

---

## 1. Chạy trên Google Colab GPU (Kết nối HTTP tới Backend ở máy khác)

Tớ đã tạo sẵn notebook [colab/run_ai_server_colab.ipynb](../colab/run_ai_server_colab.ipynb). Bạn chỉ cần làm theo 4 bước:

1. Tải các mục sau lên Google Drive (ví dụ thư mục `MyDrive/PBL6`):
   - `ai_server/`
   - `rsna_ich_full512_ens_deploy.pt`
   - `requirements.txt`
   - `colab/run_ai_server_colab.ipynb`
2. Mở file `run_ai_server_colab.ipynb` bằng **Google Colab**.
3. Vào menu **Runtime → Change runtime type → T4 GPU**.
4. Chạy lần lượt 5 cell trong notebook. Cell cuối sẽ in ra:
   - `AI SERVER PUBLIC URL`: dạng `https://xxxx-xxxx.trycloudflare.com`
   - `Web UI`: mở trực tiếp URL đó trên trình duyệt để upload file `.dcm` và xem kết quả trực quan.
   - `Predict Endpoint`: `https://xxxx-xxxx.trycloudflare.com/api/v1/predict`
   - `Header X-API-Key`: chuỗi bí mật gửi cho bạn làm Backend cấu hình.

> **Lưu ý khi dùng Colab:** URL của Cloudflare Quick Tunnel sẽ đổi mỗi lần restart phiên Colab. Khi restart, chỉ cần cập nhật lại biến `AI_SERVICE_URL` trong `.env` phía Backend. Nếu muốn URL cố định, có thể dùng **Cloudflare Named Tunnel** (miễn phí với 1 domain) hoặc **ngrok static domain** (miễn phí 1 domain cố định trên tài khoản ngrok free).

---

## 2. Cài đặt môi trường Local (Windows / Ubuntu)

### Bước 1: Tạo môi trường ảo Python (khuyên dùng Python 3.10 hoặc 3.11)

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

**Ubuntu / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
```

### Bước 2: Cài đặt thư viện

- **Nếu máy có GPU NVIDIA (CUDA 12.1):**
  ```bash
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
  pip install -r requirements.txt
  ```
- **Nếu máy chỉ có CPU (hoặc chỉ chạy thử):**
  ```bash
  pip install -r requirements.txt
  ```

### Bước 3: Cấu hình biến môi trường `.env`

```powershell
Copy-Item .env.example .env
```
Chỉnh file `.env`:
- Chạy model Ensemble v2 mới nhất (khuyên dùng): `MODEL_ARCH=ich_ensemble_v2`, `MODEL_PATH=rsna_ich_full512_ens_deploy.pt`
- Chạy model v1 cũ: `MODEL_ARCH=ich_2stage_v1`, `MODEL_PATH=rsna_ich_512_bundle.pt`
- Chạy chế độ giả lập (mock) để test nhanh API mà không cần GPU: `MODEL_ARCH=mock`

### Bước 4: Khởi chạy server

```bash
uvicorn ai_server.main:app --host 0.0.0.0 --port 8000 --reload
```

Mở trình duyệt:
- Giao diện Web UI: `http://localhost:8000`
- Tài liệu API tương tác (Swagger): `http://localhost:8000/docs`
- Health-check: `http://localhost:8000/health`

### Bước 5: Chạy bộ kiểm thử tự động

```bash
pytest -v
```

---

## 3. Đóng gói và Deploy bằng Docker (Ubuntu Server)

Các file cấu hình nằm trong thư mục `deploy/`:
- `deploy/Dockerfile`
- `deploy/docker-compose.yml`

### Chạy với Docker Compose (CPU)
```bash
cp .env.example .env
# Sửa AI_API_KEY trong .env
docker compose -f deploy/docker-compose.yml up -d --build
```

### Build image cho máy chủ có NVIDIA GPU (CUDA)
```bash
docker build -f deploy/Dockerfile \
  --build-arg BASE_IMAGE=pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime \
  -t pbl6-ich-ai:gpu .
```
Sau đó mở comment phần `deploy.resources.reservations.devices` trong `deploy/docker-compose.yml` (yêu cầu máy chủ đã cài `nvidia-container-toolkit`) rồi chạy `docker compose -f deploy/docker-compose.yml up -d`.

---

## 4. Cách thay thế / nâng cấp phiên bản model mới (v2, v3, thêm Grad-CAM)

Hệ thống dùng kiến trúc **Plugin Model Registry** (`ai_server/models/base.py` và `ai_server/models/registry.py`):

1. **Nếu chỉ train lại trọng số mới cùng kiến trúc v1:**
   - Thay file `.pt` mới và sửa `MODEL_PATH=/duong/dan/model_v1_2.pt` trong `.env` rồi khởi động lại server. **Không cần sửa 1 dòng code nào.**
2. **Nếu ra kiến trúc mới (ví dụ v2, ConvNeXt, thêm Grad-CAM):**
   - Tạo 1 file mới: `ai_server/models/ich_v2.py`.
   - Viết class kế thừa `BaseICHModel` và gắn decorator `@register_model("ich_v2")`.
   - Ghi đè `load()`, `predict_case()`, và (khi cần) `generate_heatmap()`.
   - Import file đó trong `ai_server/models/__init__.py`.
   - Đổi `.env` thành `MODEL_ARCH=ich_v2` và `MODEL_PATH=...`.
   - **Toàn bộ API routes, Web UI và hợp đồng JSON với Backend giữ nguyên 100%.**

---

## 5. Tài liệu giao tiếp gửi cho người làm Backend (ASP.NET Core)

### Điểm thống nhất quan trọng về cách gửi file giữa 2 máy khác nhau
- Trong hợp đồng JSON ban đầu, trường `file_path` là đường dẫn ổ đĩa cục bộ (`/data/scans/...`). Khi **AI Server chạy trên Google Colab (hoặc máy khác)** và **Backend chạy ở máy khác**, 2 máy **không dùng chung ổ đĩa**.
- Do đó AI Server hỗ trợ **CẢ 2 phương thức** (đều trả về **cùng 1 định dạng JSON phản hồi v1.0**):
  1. **`POST /api/v1/predict` (`multipart/form-data`) — KHUYÊN DÙNG khi 2 máy khác nhau / Colab:**
     - Header: `X-API-Key: <AI_API_KEY>`
     - Form fields:
       - `case_id`: `"c_000123"`
       - `scan_image_ids`: `'["s_000451", "s_000452"]'` (chuỗi JSON mảng ID tương ứng đúng thứ tự file gửi lên)
       - `files`: các file `.dcm` của ca chụp (gửi **tất cả các lát cắt của 1 ca trong 1 request** để Stage 2 BiLSTM+GCN hoạt động đúng)
  2. **`POST /api/v1/predict/by-path` (`application/json`) — Dùng khi chung ổ đĩa HOẶC gửi URL tải file:**
     - Giữ nguyên y hệt JSON mẫu:
       ```json
       {
         "schema_version": "1.0",
         "case_id": "c_000123",
         "images": [
           {"scan_image_id": "s_000451", "file_path": "https://be.example.com/internal/scans/s_000451.dcm"},
           {"scan_image_id": "s_000452", "file_path": "https://be.example.com/internal/scans/s_000452.dcm"}
         ]
       }
       ```
     - `file_path` hỗ trợ cả đường dẫn cục bộ (khi chung máy/NFS) lẫn `http://` / `https://` URL.

### Ví dụ gọi bằng `curl`
```bash
curl -X POST "https://<AI_SERVER_URL>/api/v1/predict" \
  -H "X-API-Key: pbl6-secret-key-change-me" \
  -F "case_id=c_000123" \
  -F 'scan_image_ids=["s_000451","s_000452"]' \
  -F "files=@/path/to/s_000451.dcm" \
  -F "files=@/path/to/s_000452.dcm"
```

### Ví dụ gọi từ Backend C# / ASP.NET Core (`HttpClient`)
```csharp
using var form = new MultipartFormDataContent();
form.Add(new StringContent(caseId), "case_id");
form.Add(new StringContent(JsonSerializer.Serialize(scanImageIds)), "scan_image_ids");

foreach (var item in dicomFiles)
{
    var streamContent = new StreamContent(File.OpenRead(item.FilePath));
    streamContent.Headers.ContentType = new MediaTypeHeaderValue("application/dicom");
    form.Add(streamContent, "files", Path.GetFileName(item.FilePath));
}

using var request = new HttpRequestMessage(HttpMethod.Post, $"{aiBaseUrl}/api/v1/predict")
{
    Content = form
};
request.Headers.Add("X-API-Key", aiApiKey);

// Đặt timeout đủ lớn (60s-120s) và gọi trong background worker
var response = await httpClient.SendAsync(request, cancellationToken);
var json = await response.Content.ReadAsStringAsync(cancellationToken);
```

### Bảng mã lỗi thống nhất (JSON `status: "error"`)

| HTTP Status | `error.code` | Ý nghĩa |
|---|---|---|
| `400` | `EMPTY_IMAGES` | Danh sách ảnh gửi lên rỗng |
| `400` | `INVALID_REQUEST` | Thiếu trường bắt buộc hoặc `scan_image_ids` không khớp số lượng file |
| `400` | `TOO_MANY_SLICES` | Vượt quá giới hạn số lát cắt trên 1 ca (`AI_MAX_SLICES_PER_CASE`) |
| `400` / `403` | `INVALID_PATH` | Đường dẫn chứa `../` hoặc nằm ngoài `AI_ALLOWED_DATA_DIR` |
| `401` | `UNAUTHORIZED` | Thiếu hoặc sai header `X-API-Key` |
| `413` | `FILE_TOO_LARGE` | File DICOM vượt quá giới hạn dung lượng (`AI_MAX_FILE_SIZE_MB`) |
| `422` | `SLICE_UNREADABLE` | Không đọc được file DICOM (kèm `scan_image_id` bị lỗi) |
| `503` | `MODEL_NOT_LOADED` | Model AI chưa nạp xong hoặc lỗi nạp trọng số |
| `500` | `INFERENCE_ERROR` | Lỗi nội bộ trong quá trình chạy model |

### Ngưỡng đề xuất để Backend seed vào `SystemConfig`
Lấy từ `meta.thresholds` của bundle `rsna_ich_512_bundle.pt`:
- `threshold_epidural = 0.45`
- `threshold_intraparenchymal = 0.50`
- `threshold_intraventricular = 0.50`
- `threshold_subarachnoid = 0.45`
- `threshold_subdural = 0.45`
- `threshold_any = 0.50`
