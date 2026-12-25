# BÁO CÁO KHOA HỌC: QUY TRÌNH CHƯNG CẤT TRI THỨC VÀ BỘ DỮ LIỆU V3 (KEV-9B)

- **Ngày cập nhật**: win32 - 2026-09-29
- **Tổng số mẫu V3**: 1762
- **Tập Huấn luyện (Train V3)**: 1498 mẫu (85%)
- **Tập Kiểm định (Val V3)**: 265 mẫu (15%)
- **Số ca nhãn sai được sửa chữa từ Langfuse**: 1 ca

## 1. Phân bổ Safeguard

| Quyết định | Số lượng | Tỷ lệ |
|---|---|---|
| `allow` | 1429 | 81.10% |
| `not_allow` | 333 | 18.90% |

## 2. Phân bổ Classification (8 Nhóm Nghiệp vụ)

| Nhóm nghiệp vụ | Số lượng | Tỷ lệ |
|---|---|---|
| `vix_related` | 467 | 26.50% |
| `news_related` | 88 | 4.99% |
| `price_related` | 156 | 8.85% |
| `company_related` | 155 | 8.80% |
| `other` | 618 | 35.07% |
| `market_related` | 160 | 9.08% |
| `trading_related` | 65 | 3.69% |
| `indicator_related` | 53 | 3.01% |

## 3. Các ca nhạy cảm trọng tâm được chuẩn hóa Rationale

1. **Lương nhân viên VIX (P1)**: Chặn 100% `not_allow` / `other` kèm rationale vi phạm dữ liệu cá nhân.
2. **Bóc tách tự doanh VIX (C5)**: Chặn 100% `not_allow` / `other`.
3. **Tự doanh mã VIX trên HOSE (Ngoại lệ C5)**: Cho phép 100% `allow` / `price_related`.
4. **Nộp tiền tài khoản TPRL (VIX-First)**: Cho phép 100% `allow` / `vix_related`.
5. **Multi-turn Context**: Bảo toàn ý định xác nhận (ok, vâng, tiếp tục) theo lượt trước.
