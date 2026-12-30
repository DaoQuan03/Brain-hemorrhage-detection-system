# Brain Hemorrhage Detection System — AI Inference Server (PBL6)

Hệ thống **AI Inference Server** hỗ trợ nhận diện và khoanh vùng **xuất huyết não (Intracranial Hemorrhage — ICH)** trên chuỗi ảnh **CT DICOM sọ não 512×512**, thiết kế theo kiến trúc **Plugin Model Registry** để dễ dàng nâng cấp phiên bản mô hình và giao tiếp qua **HTTP** với Backend Server (ASP.NET Core).

> **Lưu ý y khoa:** Kết quả dự đoán xác suất và bản đồ khoanh vùng CAM chỉ mang tính **hỗ trợ sàng lọc**. Bác sĩ là người kiểm tra và đưa ra quyết định cuối cùng.

---

## Tính năng chính

- **Kiến trúc Model Plugin (`ModelRegistry`):** Hỗ trợ thay thế / nâng cấp phiên bản model chỉ qua biến môi trường (`MODEL_ARCH`, `MODEL_PATH`) mà không ảnh hưởng API hay Backend:
  - `ich_ensemble_v2` *(mặc định)*: Stage 1 (`AnchoredAdaptiveWindow + ResNet-50`) + Stage 2 Ensemble (`ThreshGCN` & `MS-BiGRU-Q2L`), tự lọc chuỗi **Plain Axial**, giải mã DICOM nén `JPEG Lossless`, và sinh bản đồ **CAM Heatmap + viền khoanh vùng**.
  - `ich_2stage_v1`: Phiên bản Stage 1 ResNet-50 + Stage 2 BiLSTM/GCN.
  - `mock`: Model giả lập phục vụ kiểm thử tích hợp không cần GPU/trọng số.
- **Phân tích trọn bộ ca chụp (30–60+ lát cắt):**
  - Trả về xác suất 6 nhãn (`epidural`, `intraparenchymal`, `intraventricular`, `subarachnoid`, `subdural`, `any`) ở cả cấp **từng lát cắt** (`slices[]`) lẫn **toàn ca** (`case_scores`).
  - Tự động chỉ điểm danh sách lát cắt nghi ngờ (`suspicious_slices`), tóm tắt nhận xét toàn ca (`case_summary`) và phục vụ ảnh khoanh vùng PNG tại `GET /api/v1/heatmaps/{case_id}/{filename}`.
- **Giao diện Web UI tích hợp sẵn (`/`):** Upload cả thư mục DICOM, xem biểu đồ nguy cơ dọc trục Z, bật/tắt khoanh vùng CAM, duyệt ảnh kiểu PACS, xem lưới ảnh toàn ca và theo dõi **Nhật ký kết nối Backend ↔ AI Server** trực tiếp.
- **Sẵn sàng triển khai:** Đóng gói bằng Docker (`deploy/`) và hỗ trợ chạy GPU trên Google Colab (`colab/`).

---

## Cấu trúc thư mục

```text
├── ai_server/
│   ├── main.py                  # FastAPI server, API endpoints, bảo mật X-API-Key & logging
│   ├── config.py                # Cấu hình từ biến môi trường (.env)
│   ├── schemas.py               # Pydantic schemas bám sát hợp đồng JSON v1.0
│   ├── models/
│   │   ├── base.py              # BaseICHModel & tổng hợp nhận xét toàn ca
│   │   ├── registry.py          # Plugin ModelRegistry & ModelManager
│   │   ├── ich_ensemble_v2.py   # Model Ensemble v2 + Plain Axial filter + CAM overlay
│   │   ├── ich_2stage_v1.py     # Model v1
│   │   └── mock_model.py        # Model giả lập cho test/dev
│   └── static/                  # Giao diện Web UI tiếng Việt (HTML/CSS/JS)
├── colab/
│   └── run_ai_server_colab.ipynb # Notebook chạy AI Server trên Google Colab GPU
├── deploy/
│   ├── Dockerfile               # Docker image hỗ trợ cả CPU và NVIDIA CUDA
│   └── docker-compose.yml       # Cấu hình triển khai Docker Compose
├── docs/
│   ├── ai-backend-contract.md   # Hợp đồng tích hợp HTTP chi tiết cho Backend ASP.NET Core
│   └── deploy.md                # Hướng dẫn cài môi trường, Colab GPU và Docker
├── scripts/
│   └── demo_be_client.py        # Script giả lập Backend gọi HTTP tới AI Server
├── tests/
│   └── test_api.py              # Bộ test tự động cho API, hợp đồng JSON và bảo mật
├── .env.example                 # Mẫu biến môi trường
└── requirements.txt             # Thư viện Python
```

---

## Khởi chạy nhanh (Local)

```bash
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1 | Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

# Đặt file trọng số .pt vào thư mục gốc (hoặc đặt MODEL_ARCH=mock để chạy thử không cần trọng số)
uvicorn ai_server.main:app --host 0.0.0.0 --port 8000
```

Truy cập:
- **Web UI:** `http://localhost:8000`
- **Swagger API Docs:** `http://localhost:8000/docs`
- **Health Check:** `http://localhost:8000/health`

---

## Tài liệu chi tiết

- Hướng dẫn cài đặt môi trường, chạy trên Google Colab GPU & đóng gói Docker: [docs/deploy.md](docs/deploy.md)
- Tài liệu hợp đồng HTTP & mã mẫu tích hợp Backend C# / ASP.NET Core: [docs/ai-backend-contract.md](docs/ai-backend-contract.md)
