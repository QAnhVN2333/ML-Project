# Dự đoán Mức độ Hài lòng của Hành khách Hàng không

## 1. Thành viên nhóm
| Vai trò | Họ và tên | Mã sinh viên | Phần phụ trách chính |
| :--- | :--- | :--- | :--- |
| Trưởng nhóm | Ngô Quang Anh | 24001967 | Tiền xử lý dữ liệu chung, Mô hình Nhóm 1 (Decision Tree, Gaussian Naïve Bayes), Tổng hợp Báo cáo & Slide |
| Thành viên | Mai Công | 24001981 | Giảm chiều (PCA, TruncatedSVD), Mô hình Nhóm 2 (Logistic Regression), Chuyển đổi Hồi quy (2.4c) |
| Thành viên | Hoàng Gia Bảo | 24001976 | Phân cụm (K-Means, GMM), Mô hình Nhóm 3 (SVM) |

## 2. Nguồn dữ liệu và Cách thiết lập
* **Tên bộ dữ liệu:** [Airline Passenger Satisfaction](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction)
* **Quy mô:** Tập `train.csv` gồm 103.904 bản ghi, 23 trường có ý nghĩa (22 thuộc tính đầu vào gồm cả định lượng và định tính + 01 nhãn nhị phân `satisfaction`). Để tối ưu tốc độ huấn luyện cho các mô hình phức tạp (SVM, MLP), nhóm thực hiện lấy mẫu ngẫu nhiên phân tầng (stratified sampling) gồm **15.000 mẫu** (`random_state=42`).

### Hướng dẫn cài đặt dữ liệu
1. Truy cập link Kaggle ở trên và tải bộ dữ liệu về máy.
2. Giải nén và copy file `train.csv` vào thư mục `data/` của dự án:
   ```text
   data/train.csv
   ```

## 3. Cài đặt môi trường
Yêu cầu Python >= 3.9. Cài đặt các thư viện cần thiết bằng lệnh:
```bash
pip install -r requirements.txt
```

## 4. Cấu trúc mã nguồn và notebook
```text
src/
  constants.py
  preprocessing.py
  dim_reduction.py
  clustering.py
  evaluation.py
notebook/
  01_eda_preprocessing.ipynb
  02a_dim_reduction.ipynb
  02b_clustering.ipynb
  03a_decision_tree.ipynb
  03b_logistic_regression.ipynb
  03c_svm.ipynb
  04_regression_conversion.ipynb
  midterm_submission.ipynb
  midterm_standalone.ipynb
reports/
  figures/
  tables/
```

Thư mục notebook dùng tên `notebook/`, thống nhất với các hướng dẫn của repo. Các notebook riêng theo thành viên giúp hạn chế xung đột Git; `midterm_submission.ipynb` là notebook điều phối theo cấu trúc module `src/`. Các module trong `src/` là khung API dùng chung; riêng các thành phần phục vụ mốc Giữa kỳ (`preprocessing.py`, `dim_reduction.py`, `evaluation.py`) đã hoàn thiện đầy đủ và được kiểm chứng chạy thông suốt. Hằng số và schema kết quả dùng chung nằm trong `src/constants.py`.

**Lưu ý về phiên bản chạy độc lập (`midterm_standalone.ipynb` / `NgoQuangAnh_23_midterm_standalone.ipynb`):** File `midterm_standalone.ipynb` đã gộp toàn bộ hằng số và hàm phụ trợ từ `src/constants.py`, `src/preprocessing.py`, `src/dim_reduction.py` và `src/evaluation.py` vào trực tiếp bên trong notebook, do đó **có thể chạy một mình** (`Restart & Run All`) mà không cần thư mục `src/` đi kèm. Phiên bản này bao gồm đầy đủ kiểm tra hợp lệ dữ liệu, thống kê mô tả **sau chuẩn hóa**, đối chiếu Scree & scatter toàn bộ 12.000 mẫu cho cả **PCA** và **TruncatedSVD**, kiểm chứng nhanh `pca_1_3` vs. `svd_1_3`, cùng toàn bộ 24 cấu hình phân loại (bảng kết quả gồm cả `fit_seconds`, Train–Validation Gap, Confusion Matrix và ROC Curve). Người chạy chỉ cần cài đặt `requirements.txt` và đặt `train.csv` vào `data/train.csv` (hoặc đặt `train.csv` cùng thư mục với file `.ipynb`).

## 5. Các kịch bản thực nghiệm
Hệ thống thực nghiệm bám sát đề cương Bài toán Phân loại:
1. **Tiền xử lý (Đã xong ở Giữa kỳ):** Loại bỏ cột định danh (`Unnamed: 0`, `id`), kiểm tra giá trị hợp lệ, điền giá trị thiếu ở `Arrival Delay in Minutes` bằng trung vị (Median), One-Hot Encoding các biến phân loại và chuẩn hóa bằng `StandardScaler`, kèm kiểm chứng mô tả dữ liệu **sau chuẩn hóa** (`Mean ≈ 0, Std = 1, 0 NaN`).
2. **Giảm chiều & Trực quan hóa (Đã xong ở Giữa kỳ):** So sánh **PCA** và **TruncatedSVD**, khảo sát 4–6 thành phần chính theo phương sai giải thích (Explained Variance), thống kê mô tả 5 thành phần đầu, trực quan hóa từng cặp chiều trên toàn bộ 12.000 mẫu Train 4:1 cho cả hai phương pháp, trích xuất tập giảm còn **1/3 số chiều ban đầu (`pca_1_3`)** và kiểm chứng nhanh với `svd_1_3`.
3. **Phân cụm không giám sát (Cuối kỳ):** Bỏ cột nhãn, chạy **K-Means** và **GMM**, đối chiếu cụm với nhãn thực tế bằng Silhouette Score và Adjusted Rand Index (ARI).
4. **Phân loại (Classification):** Đã hoàn thành **Decision Tree** (Nhóm 1, baseline) và **Logistic Regression** (Nhóm 2) trên 24 cấu hình ở Giữa kỳ; giai đoạn Cuối kỳ bổ sung **SVM** (Nhóm 3) và **Gaussian Naïve Bayes (`GaussianNB`, Nhóm 1 — đại diện cách tiếp cận sinh)**. So sánh các mô hình trên:
   * Dữ liệu gốc vs. Dữ liệu đã giảm 1/3 số chiều.
   * 3 tỷ lệ chia Train:Validation gồm `4:1` (80:20), `7:3` (70:30), `6:4` (60:40).
   * Đánh giá Overfitting, áp dụng Regularization (`max_depth`, `min_samples_leaf`, `ccp_alpha`, tuning `C, gamma` qua `k-fold CV`, chốt trên `test.csv`) và đối chiếu cách tiếp cận sinh/phân biệt.
5. **Chuyển đổi sang Hồi quy (Mục 2.4c — Cuối kỳ):** Sử dụng xác suất dự đoán (`predict_proba`) từ mô hình Logistic Regression làm nhãn liên tục mới, huấn luyện và so sánh 02 mô hình hồi quy (Linear Regression, KNN Regressor) trên dữ liệu gốc và dữ liệu giảm 1/3 chiều.
