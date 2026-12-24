# HƯỚNG DẪN HUẤN LUYỆN VÀ TRIỂN KHAI KEV-9B CHO VIX-AI

Thư mục này chứa toàn bộ pipeline trích xuất dữ liệu, định dạng, huấn luyện LoRA và phục vụ suy luận mô hình **Kev-9B** (Jared Palmer) chuyên trách cho hệ thống quyết định **System 1** của VIX-AI.

---

## 1. TẠI SAO LẠI FINE-TUNE KEV-9B?
- **Khắc phục triệt để hạn chế của Laya 322M**: Laya 322M bị nghẽn chú ý (Attention Dilution) khi đưa quá nhiều quy định vào prompt.
- **Học thẳng vào trọng số (Weights)**: Thay vì chỉnh prompt bằng tay và chịu rủi ro "sửa từ này hỏng từ khác", Kev học trực tiếp phân loại từ hàng nghìn mẫu Langfuse thực tế.
- **Kế thừa Pointer Head**: Dùng `--init_from jaredpalmer/kev-9b` để kế thừa sẵn bộ đầu đọc quyết định (readout head), chỉ cần train thêm các ca biên tiếng Việt tài chính.

---

## 2. QUY TRÌNH 3 BƯỚC THỰC HIỆN

### Bước 1: Trích xuất và chuẩn hóa dữ liệu từ Langfuse
Lệnh này sẽ tự động đọc các file log/trace từ thư mục `log_comparator/reports/`, loại bỏ trùng lặp, gắn nhãn các ca biên hiểm hóc và chia thành `train.jsonl` (85%) và `val.jsonl` (15%):
```bash
python finetune_kev_9b/export_langfuse_dataset.py
```
*Kết quả xuất ra tại*: `finetune_kev_9b/data/train.jsonl` và `val.jsonl`.

### Bước 2: Cài đặt Kev SDK & Chạy Huấn luyện LoRA
Cài đặt thư viện Kev từ repo chính thức:
```bash
pip install git+https://github.com/jaredpalmer/kev.git
```

Chạy huấn luyện trên GPU NVIDIA L40 (48GB VRAM):
```bash
python finetune_kev_9b/train_kev_9b.py --epochs 3 --batch_size 4 --grad_accum 4 --lr 2e-4
```
*Thời gian huấn luyện*: ~45 – 60 phút trên GPU L40. Trọng số mới sẽ được lưu tại `checkpoints/vix-kev-9b`.

*(Ghi chú: Nếu cần chạy mô hình siêu nhẹ và nhanh hơn nữa, có thể đổi cờ `--init_from jaredpalmer/kev-4b` hoặc `jaredpalmer/kev-0.8b`)*

### Bước 3: Khởi động Server Suy luận & Đánh giá
Khởi động máy chủ API Kev (chạy cổng 8001):
```bash
python finetune_kev_9b/serve_kev.py
```

Chạy script đánh giá benchmark trên 20 ca biên trọng yếu:
```bash
python finetune_kev_9b/evaluate_kev.py http://localhost:8001
```

---

## 3. CẤU TRÚC FILE
- `export_langfuse_dataset.py`: Script trích xuất và chuẩn hóa dataset từ Langfuse.
- `train_kev_9b.py`: Script chạy huấn luyện LoRA kế thừa với cấu hình tối ưu GPU L40.
- `serve_kev.py`: API Server FastAPI tương thích cả chuẩn `/v1/systemone` và `/v1/predict`.
- `evaluate_kev.py`: Công cụ kiểm thử tự động đo độ chính xác và độ trễ.
