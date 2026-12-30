# Tài liệu Hợp đồng Tích hợp HTTP: Backend (ASP.NET Core) ↔ AI Server (PBL6)

- **Phiên bản hợp đồng (`schema_version`):** `1.0`
- **Model AI đang triển khai:** `ich_ensemble_v2` (`rsna_ich_full512_ens_v1` — Stage 1 ResNet-50 AdaptiveWindow + Stage 2 Ensemble ThreshGCN & MS-BiGRU-Q2L + CAM Heatmap)
- **Mục đích:** Tài liệu duy nhất để đội Backend (C# / ASP.NET Core) cài đặt lớp `IAiService` (`HttpAiService`), ánh xạ kết quả vào CSDL và đồng bộ với [pbl67.json](../pbl67.json) & [AGENTS.md](../AGENTS.md).

---

## 1. Luồng giao tiếp tổng thể giữa 2 server

```mermaid
sequenceDiagram
    participant FE as Frontend
    participant BE as Backend (ASP.NET Core)
    participant BG as BE Background Worker
    participant AI as AI Server (FastAPI + GPU)

    FE->>BE: POST /api/Case/{id}/scans (upload nhiều file .dcm)
    BE->>BE: Lưu file .dcm gốc lên ổ đĩa + tạo bản ghi ScanImage
    BE->>BE: Xuất ảnh .png mô não (chỉ cho FE xem) + đặt trạng thái processing
    BE-->>FE: 202/200 Accepted (không chờ AI chạy xong)

    BG->>AI: POST /api/v1/predict?include_heatmap=true (multipart/form-data, toàn bộ .dcm của ca)
    AI-->>BG: 200 OK (JSON: slices[], case_scores, case_summary, suspicious_slices)

    loop Với mỗi slice có heatmap_path != null
        BG->>AI: GET {heatmap_path} (Header X-API-Key)
        AI-->>BG: image/png (ảnh khoanh vùng CAM)
        BG->>BG: Lưu PNG heatmap vào ổ đĩa của Backend
    end

    BG->>BG: Lưu DetectionResult + đối chiếu SystemConfig tính priorityLevel
    BG->>BG: Nếu khẩn cấp -> tạo bảng Alert + đẩy SignalR cho bác sĩ onShift=true
```

---

## 2. Cấu hình kết nối phía Backend (không viết cứng trong code)

Thêm vào `appsettings.json` / biến môi trường `.env` của Backend:

```json
{
  "AiService": {
    "UseMock": false,
    "BaseUrl": "https://<AI_SERVER_DOMAIN>",
    "ApiKey": "<pbl6-secret-key-change-me>",
    "TimeoutSeconds": 180,
    "MaxRetries": 2
  }
}
```

- **Xác thực:** Mọi request gọi sang AI Server (trừ `/health` và `/api/v1/models`) bắt buộc gửi header:
  ```http
  X-API-Key: <AI_API_KEY>
  ```
- **Truy vết log (khuyên dùng):** Backend gửi kèm header `X-Request-ID: <guid>` (AI Server sẽ log và trả lại đúng `X-Request-ID` đó trong response header).
- **Giới hạn dung lượng upload:** 1 ca 40–60 lát `.dcm` nặng khoảng `20–50 MB`. Phía Backend cần nâng giới hạn upload lên tối thiểu **`150 MB`** (`MultipartBodyLengthLimit` / `[RequestSizeLimit(150_000_000)]`).

---

## 3. Quy định bắt buộc về file ảnh gửi sang AI Server

1. **BẮT BUỘC gửi file DICOM (`.dcm`) gốc — KHÔNG gửi `.png`/`.jpg`:**
   - Model `ich_ensemble_v2` dùng giá trị **Hounsfield Unit (HU) 12–16 bit gốc (`[-800, 2000]`)** để dựng 3 cửa sổ động (Brain / Subdural / Bone) và dùng metadata DICOM (`RescaleSlope`, `RescaleIntercept`, `BitsStored`, `PixelRepresentation`, `ImagePositionPatient[2]`, `ImageOrientationPatient`, `SeriesInstanceUID`). Ảnh PNG/JPG 8-bit đã mất dữ liệu HU và metadata nên sẽ làm model chạy sai.
2. **Gửi trọn bộ tất cả các lát cắt của 1 Ca trong 1 request duy nhất:**
   - Không gọi AI lẻ từng ảnh. Nhánh Stage 2 (`ThreshGCN` + `MS-BiGRU-Q2L`) cần toàn bộ chuỗi lát cắt dọc trục Z của ca chụp.
3. **AI Server tự lọc chuỗi Plain Axial & sắp xếp trục Z:**
   - Nếu ca chụp tải lên có lẫn ảnh Scout / Topogram / Coronal / Sagittal / Bone / trùng vị trí Z, AI Server sẽ tự động chọn đúng 1 chuỗi **Plain Axial** tốt nhất và sắp xếp từ đáy sọ lên đỉnh đầu.
   - Do đó số phần tử trả về (`n_slices`) có thể **nhỏ hơn** số file Backend gửi đi. Backend **luôn ánh xạ kết quả theo `scan_image_id`** (không ánh xạ theo thứ tự mảng gửi đi); những `ScanImage` không có trong `slices[]` được hiểu là lát bị lọc ngoài chuỗi Axial (không phải lỗi).

---

## 4. Danh sách Endpoints của AI Server

| Phương thức | Endpoint | Header bắt buộc | Mô tả |
|---|---|---|---|
| `GET` | `/health` | Không | Kiểm tra AI Server & GPU đã nạp model xong chưa (`status == "ok"` và `model_loaded == true`). |
| `GET` | `/api/v1/models` | Không | Lấy tên kiến trúc đang chạy, phiên bản model, danh sách 6 nhãn, ngưỡng tham chiếu. |
| `POST` | `/api/v1/predict` | `X-API-Key` | **Endpoint chính (khuyên dùng qua HTTP giữa 2 máy).** Nhận `multipart/form-data` chứa các file `.dcm` của 1 ca. |
| `GET` | `/api/v1/heatmaps/{case_token}/{filename}` | `X-API-Key` | Tải file ảnh PNG khoanh vùng CAM tương ứng với `heatmap_path` trả về trong JSON. |
| `POST` | `/api/v1/predict/by-path` | `X-API-Key` | Chỉ dùng khi BE và AI chung ổ đĩa/NFS HOẶC BE gửi URL HTTP(S) cho từng ảnh. |

---

## 5. Chi tiết Hợp đồng Request & Response (v1.0)

### 5.1. Kiểm tra sức khỏe — `GET /health`
Response `200 OK`:
```json
{
  "status": "ok",
  "service": "pbl6-ich-ai-server",
  "schema_version": "1.0",
  "model_loaded": true,
  "model_arch": "ich_ensemble_v2",
  "model_version": "rsna_ich_full512_ens_v1",
  "device": "cuda",
  "gpu_name": "Tesla T4"
}
```

### 5.2. Suy luận toàn ca — `POST /api/v1/predict`

- **Query parameters:**
  - `include_heatmap=true` *(mặc định `true`)*: sinh ảnh PNG khoanh vùng CAM cho các lát nghi ngờ và trả đường dẫn tải trong `heatmap_path`.
  - `include_preview=false` *(mặc định `false`, **Backend luôn giữ `false`** để JSON nhẹ; chỉ Web UI dùng `true`)*.
- **Body (`multipart/form-data`):**
  - `case_id` *(string, bắt buộc)*: mã ca chụp phía Backend (ví dụ `"123"` hoặc `"c_000123"`).
  - `scan_image_ids` *(string JSON array, khuyên dùng bắt buộc)*: mảng ID `ScanImage` phía Backend khớp **đúng thứ tự** với danh sách `files`, ví dụ: `["451", "452", "453"]`.
  - `files` *(nhiều file `.dcm`, bắt buộc)*: toàn bộ file DICOM của ca chụp.

#### Phản hồi thành công (`200 OK`):
```json
{
  "schema_version": "1.0",
  "case_id": "123",
  "status": "ok",
  "n_slices": 40,
  "slices": [
    {
      "scan_image_id": "451",
      "slice_idx": 0,
      "z_position": -12.5,
      "probs": {
        "epidural": 0.0021,
        "intraparenchymal": 0.0310,
        "intraventricular": 0.0043,
        "subarachnoid": 0.0189,
        "subdural": 0.8120,
        "any": 0.8347
      },
      "is_suspicious": true,
      "triggered_labels": ["subdural", "any"],
      "top_subtype": "subdural",
      "heatmap_path": "/api/v1/heatmaps/123/451_cam.png"
    },
    {
      "scan_image_id": "452",
      "slice_idx": 1,
      "z_position": -7.5,
      "probs": {
        "epidural": 0.0012,
        "intraparenchymal": 0.0045,
        "intraventricular": 0.0010,
        "subarachnoid": 0.0028,
        "subdural": 0.0091,
        "any": 0.0142
      },
      "is_suspicious": false,
      "triggered_labels": [],
      "top_subtype": null,
      "heatmap_path": null
    }
  ],
  "case_scores": {
    "epidural": 0.0084,
    "intraparenchymal": 0.0412,
    "intraventricular": 0.0060,
    "subarachnoid": 0.0227,
    "subdural": 0.8120,
    "any": 0.8347
  },
  "case_summary": {
    "n_total_slices": 40,
    "n_suspicious_slices": 5,
    "suspicious_slice_indices": [14, 15, 16, 17, 18],
    "top_slice_idx": 16,
    "top_scan_image_id": "466",
    "top_subtype": "subdural",
    "triggered_labels": ["subdural", "any"],
    "z_range_mm": [-12.5, 7.5],
    "note_vi": "AI nghi ngờ có dấu hiệu xuất huyết trên 5/40 lát cắt (lát #15, #16, #17, #18, #19; trục Z: -12.5 → 7.5 mm). Toàn ca: mức nghi ngờ tổng thể (any) 83.5%, loại nổi bật: Dưới màng cứng (subdural) (81.2%). Kết quả AI chỉ mang tính hỗ trợ sàng lọc, cần bác sĩ kiểm tra và xác nhận."
  },
  "suspicious_slices": [
    {
      "scan_image_id": "451",
      "slice_idx": 0,
      "z_position": -12.5,
      "any_prob": 0.8347,
      "top_subtype": "subdural",
      "top_subtype_prob": 0.8120,
      "triggered_labels": ["subdural", "any"],
      "heatmap_path": "/api/v1/heatmaps/123/451_cam.png"
    }
  ],
  "warnings": [],
  "inference_ms": 1840
}
```

#### Phản hồi lỗi (`4xx` / `5xx`):
```json
{
  "schema_version": "1.0",
  "case_id": "123",
  "status": "error",
  "error": {
    "code": "SLICE_UNREADABLE",
    "message": "Không đọc được file DICOM",
    "scan_image_id": "452"
  }
}
```

### 5.3. Tải ảnh khoanh vùng CAM — `GET /api/v1/heatmaps/{case_token}/{filename}`
- Với mọi lát có `heatmap_path != null` (ví dụ `"/api/v1/heatmaps/123/451_cam.png"`), Backend ghép `{BaseUrl}{heatmap_path}` và gửi `GET` kèm header `X-API-Key`.
- **Bắt buộc lưu file PNG tải về vào ổ đĩa của Backend** (vì ảnh trên AI Server / Colab chỉ là file tạm thời), sau đó lưu đường dẫn cục bộ của Backend vào `DetectionResult.heatmapPath`.

---

## 6. Ánh xạ vào CSDL Backend & Các điểm cần bổ sung trong `pbl67.json`

### 6.1. Bảng ánh xạ AI JSON → CSDL Backend (`DetectionResult` & `Case`)

| Bảng / Cột Backend | Nguồn từ AI JSON | Ghi chú |
|---|---|---|
| `DetectionResult.scanImageId` | `int.Parse(slice.scan_image_id)` | Khớp 1-1 với bản ghi `ScanImage` |
| `DetectionResult.confidence` | `slice.probs.any` | Độ tin cậy tổng thể của lát cắt (float `0..1`) |
| `DetectionResult.hasHemorrhage` | BE tự kiểm tra `slice.probs[lbl] >= threshold[lbl]` (hoặc `slice.is_suspicious`) | Nên đối chiếu với ngưỡng `SystemConfig` của BE |
| `DetectionResult.hemorrhageType` | `slice.top_subtype` | `null` nếu không nghi ngờ xuất huyết |
| `DetectionResult.heatmapPath` | Đường dẫn local trên BE sau khi tải `slice.heatmap_path` | `null` với lát bình thường |
| `DetectionResult.location` | `null` | Model hiện tại là phân loại + CAM, không gán nhãn vị trí giải phẫu |
| `DetectionResult.volume` | `null` hoặc `0` | Model hiện tại không đo thể tích (ml) |
| `Case.priorityLevel` | **BE tự tính từ `case_scores` và `SystemConfig`** | `2` (Khẩn cấp) nếu tồn tại ít nhất 1 nhãn có `case_scores[lbl] >= threshold_<lbl>`; ngược lại `0`/`1` |

### 6.3. Cấu hình ngưỡng mặc định cho bảng `SystemConfig` phía Backend
Seed 6 khóa cấu hình trong `system_configs` (Backend cho phép Admin thay đổi qua giao diện quản trị):
- `threshold_epidural = 0.95`
- `threshold_intraparenchymal = 0.95`
- `threshold_intraventricular = 0.95`
- `threshold_subarachnoid = 0.95`
- `threshold_subdural = 0.95`
- `threshold_any = 0.98`


## 7. Bảng mã lỗi & Chính sách Retry phía Backend

| HTTP Status | `error.code` | Ý nghĩa | Hành động phía Backend |
|---|---|---|---|
| `400` | `EMPTY_IMAGES` | Không có file ảnh gửi lên | **Không retry** → báo lỗi ca `failed` |
| `400` | `INVALID_REQUEST` | `scan_image_ids` sai định dạng hoặc không khớp số file | **Không retry** → kiểm tra bug phía BE |
| `400` | `TOO_MANY_SLICES` | Vượt quá giới hạn số lát cắt (`1000`) | **Không retry** → báo lỗi ca `failed` |
| `401` | `UNAUTHORIZED` | Thiếu hoặc sai header `X-API-Key` | **Không retry** → kiểm tra cấu hình `.env` |
| `413` | `FILE_TOO_LARGE` | File vượt quá `50 MB` | **Không retry** → báo lỗi ca `failed` |
| `422` | `SLICE_UNREADABLE` | File DICOM hỏng / không đọc được (có kèm `error.scan_image_id`) | **Không retry** → đánh dấu ảnh/ca `failed`, thông báo quản trị viên |
| `503` | `MODEL_NOT_LOADED` | AI Server đang khởi động / nạp model | **Retry** tối đa 2–3 lần (chờ 5s, 10s) |
| `500` / Timeout | `INFERENCE_ERROR` | Lỗi tạm thời hoặc quá thời gian xử lý | **Retry** tối đa 2 lần rồi đánh dấu `failed` |

## 9. Checklist nghiệm thu tích hợp 2 server

- [ ] Backend đọc `BaseUrl` và `ApiKey` từ `.env`/`appsettings.json` (không hardcode).
- [ ] `GET /health` từ máy Backend sang AI Server trả `200 OK` và `"model_loaded": true`.
- [ ] Upload 1 ca ~40 lát `.dcm` thành công, không bị lỗi `413` hay timeout.
- [ ] Backend map đúng kết quả theo `scan_image_id` kể cả khi AI lọc bớt lát ngoài chuỗi Axial.
- [ ] Backend tải được ảnh PNG từ `heatmap_path` về lưu trên ổ đĩa của Backend.
- [ ] Backend tự tính `priorityLevel` từ `case_scores` và ngưỡng trong `SystemConfig`, tạo `Alert` và bắn SignalR cho bác sĩ `onShift = true`.
- [ ] Test trường hợp gửi sai `X-API-Key` (`401`) và gửi file hỏng (`422 SLICE_UNREADABLE`) được xử lý gọn, đánh dấu ca `failed`, không làm treo worker.
