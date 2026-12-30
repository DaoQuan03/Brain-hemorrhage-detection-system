"""Script giả lập Backend Server ở máy khác gửi ảnh DICOM qua HTTP tới AI Server (Colab/Docker).

Không cần cài thêm bất kỳ thư viện ngoài nào (chỉ dùng Python chuẩn).
Cách chạy trên PowerShell (máy local):
    python scripts/demo_be_client.py --url https://xxxx.trycloudflare.com --api-key pbl6-secret-key-change-me path/to/slice1.dcm path/to/slice2.dcm
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import List


def build_multipart_body(
    case_id: str,
    file_paths: List[Path],
) -> tuple[bytes, str]:
    boundary = f"----PBL6Boundary{uuid.uuid4().hex}"
    chunks: List[bytes] = []

    def add_field(name: str, value: str) -> None:
        chunks.append(f"--{boundary}\r\n".encode())
        chunks.append(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode())
        chunks.append(f"{value}\r\n".encode())

    scan_ids = [p.stem for p in file_paths]
    add_field("case_id", case_id)
    add_field("scan_image_ids", json.dumps(scan_ids))

    for p in file_paths:
        data = p.read_bytes()
        chunks.append(f"--{boundary}\r\n".encode())
        chunks.append(
            f'Content-Disposition: form-data; name="files"; filename="{p.name}"\r\n'.encode()
        )
        chunks.append(b"Content-Type: application/dicom\r\n\r\n")
        chunks.append(data)
        chunks.append(b"\r\n")

    chunks.append(f"--{boundary}--\r\n".encode())
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Giả lập Backend gọi HTTP tới PBL6 AI Server")
    parser.add_argument("--url", required=True, help="URL gốc của AI Server (ví dụ https://xxxx.trycloudflare.com)")
    parser.add_argument("--api-key", default="pbl6-secret-key-change-me", help="Giá trị header X-API-Key")
    parser.add_argument("--case-id", default="c_local_demo_001", help="Mã ca chụp")
    parser.add_argument("files", nargs="*", help="Đường dẫn tới 1 hoặc nhiều file .dcm trên máy local")
    args = parser.parse_args()

    base_url = args.url.rstrip("/")

    # 1. Kiểm tra /health trước
    print(f"[1/2] Kiểm tra kết nối tới {base_url}/health ...")
    req_health = urllib.request.Request(f"{base_url}/health", method="GET")
    try:
        with urllib.request.urlopen(req_health, timeout=30) as resp:
            health_data = json.loads(resp.read().decode("utf-8"))
            print("  -> Health OK:", json.dumps(health_data, ensure_ascii=False))
    except Exception as exc:
        print(f"  -> Lỗi kết nối /health: {exc}")
        return 1

    if not args.files:
        print("\nChưa truyền đường dẫn file .dcm nào, dừng ở bước kiểm tra /health.")
        print("Để gửi ảnh DICOM thật, chạy thêm đường dẫn file .dcm ở cuối lệnh.")
        return 0

    paths = [Path(f) for f in args.files]
    for p in paths:
        if not p.is_file():
            print(f"Không tìm thấy file trên máy local: {p}")
            return 1

    # 2. Gửi ảnh DICOM sang POST /api/v1/predict
    print(f"\n[2/2] Đang gửi {len(paths)} file DICOM (case_id={args.case_id}) lên GPU AI Server...")
    body, content_type = build_multipart_body(args.case_id, paths)
    req_pred = urllib.request.Request(
        f"{base_url}/api/v1/predict",
        data=body,
        method="POST",
        headers={
            "Content-Type": content_type,
            "X-API-Key": args.api_key,
        },
    )

    try:
        with urllib.request.urlopen(req_pred, timeout=120) as resp:
            result = json.loads(resp.read().decode("utf-8"))
            print("\n=== KẾT QUẢ JSON TRẢ VỀ CHO BACKEND ===")
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0
    except urllib.error.HTTPError as err:
        err_text = err.read().decode("utf-8", errors="replace")
        print(f"\n=== AI SERVER TRẢ MÃ LỖI HTTP {err.code} ===")
        print(err_text)
        return 1
    except Exception as exc:
        print(f"\nLỗi khi gửi request: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
