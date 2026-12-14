# Bảng Theo dõi Tiến độ Đồ án (MAT 3533)

## SPRINT 1: MỐC NỘP BÀI GIỮA KỲ (Hạn chót: 23:59 ngày 06/12/2026)
*Phạm vi bắt buộc: Tiền xử lý + Giảm chiều/Trực quan + Ít nhất 02 mô hình phân loại + Bộ 4 file rời (không code trong Report/Slide).*

- [x] Chốt đề tài & Đăng ký form (Kiểm tra lại STT nhóm trên bảng lớp)
- [x] **01/12:** Tiền xử lý dữ liệu (`train.csv` -> 15k mẫu, Impute, One-Hot, Scaler, chia 4:1, 7:3, 6:4) + Biểu đồ EDA (**Ngô Quang Anh**)
- [x] **01/12:** Giảm chiều `PCA` & `TruncatedSVD`, Scree plot, Scatter 4-6 thành phần, xuất dữ liệu giảm 1/3 chiều (**Mai Công**)
- [x] **02/12:** Chạy Mô hình 1 `Decision Tree` trên data gốc & giảm 1/3 chiều (**Ngô Quang Anh**)
  - [x] Dữ liệu gốc: ba tỷ lệ chia đã chạy trên train.csv
- [x] Dữ liệu giảm 1/3 chiều: chờ hoàn thiện API PCA/TruncatedSVD của Mai Công
- [x] **02/12:** Chạy Mô hình 2 `Logistic Regression` trên data gốc & giảm 1/3 chiều (**Mai Công**)
- [x] **03/12:** Gộp code giữa kỳ vào 01 file sạch `< 5MB`, test `Restart & Run All` không lỗi (**Ngô Quang Anh + Mai Công**)
- [ ] **04/12:** Hoàn thiện Báo cáo Giữa kỳ (`report.pdf`, Times New Roman 13, giãn dòng 1.3-1.5, **KHÔNG CHÈN CODE**) (**Cả nhóm - Ngô Quang Anh tổng hợp**)
- [ ] **05/12:** Hoàn thiện Slide thuyết trình (`presentation.pdf/.pptx`, **KHÔNG CHÈN CODE**) (**Ngô Quang Anh**)
- [ ] **05/12:** Kiểm tra file `readme.md` (đủ thông tin thành viên + phân công, link tải data, cấu trúc thư mục/kịch bản) (**Ngô Quang Anh**)
- [ ] **06/12 (trước 20:00):** Trưởng nhóm nộp 4 file rời (KHÔNG NÉN) đúng quy chuẩn đặt tên lên hệ thống (**Ngô Quang Anh**)

## SPRINT 2: MỐC THI CUỐI KỲ (Sau ngày 06/12)
- [ ] Thực hiện Phân cụm không giám sát: `K-Means` & `GMM` (**Hoàng Gia Bảo**)
- [ ] Chạy Mô hình 3: `SVM` trên đủ 3 tỷ lệ và 2 dạng dữ liệu (**Hoàng Gia Bảo**)
- [ ] Bổ sung `GaussianNB` (Naïve Bayes sinh, Nhóm 1) trên đủ 3 tỷ lệ và 2 dạng dữ liệu; đối chiếu sinh/phân biệt (**Ngô Quang Anh**)
- [ ] Áp dụng Regularization giảm Overfit cho Decision Tree, Logistic Regression và SVM (**Ngô Quang Anh, Mai Công, Hoàng Gia Bảo**)
- [ ] Thực hiện Mục 2.4(c): Chuyển đổi bài toán sang Hồi quy (`Linear Regression` & `KNN Regressor`) (**Mai Công**)
- [ ] Nâng cấp Báo cáo lên đủ 15–20 trang + Cập nhật Slide + Nộp bản Final
