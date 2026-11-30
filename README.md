# Dự đoán Mức độ Hài lòng của Hành khách Hàng không (Airline Passenger Satisfaction)

Đồ án Bài tập lớn môn **Học máy (Machine Learning) - Mã học phần: MAT 3533**.

## 1. Thành viên nhóm
| Vai trò | Họ và tên | Mã sinh viên | Phần phụ trách chính |
| :--- | :--- | :--- | :--- |
| Trưởng nhóm (A) | [Họ tên A] | [Mã SV A] | Tiền xử lý dữ liệu chung, Mô hình Nhóm 1 (Decision Tree), Tổng hợp Báo cáo & Slide |
| Thành viên (B) | [Họ tên B] | [Mã SV B] | Giảm chiều (PCA, TruncatedSVD), Mô hình Nhóm 2 (Logistic Regression), Chuyển đổi Hồi quy (2.4c) |
| Thành viên (C) | [Họ tên C] | [Mã SV C] | Phân cụm (K-Means, GMM), Mô hình Nhóm 3 (SVM) |

## 2. Nguồn dữ liệu và Cách thiết lập
* **Tên bộ dữ liệu:** Airline Passenger Satisfaction
* **Link tải dữ liệu gốc (Kaggle):** https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction
* **Quy mô:** Tập `train.csv` gồm 103.904 bản ghi, 23 trường có ý nghĩa (22 thuộc tính đầu vào gồm cả định lượng và định tính + 01 nhãn nhị phân `satisfaction`). Để tối ưu tốc độ huấn luyện cho các mô hình phức tạp (SVM, MLP), nhóm thực hiện lấy mẫu ngẫu nhiên phân tầng (stratified sampling) gồm **15.000 mẫu** (`random_state=42`).

### Hướng dẫn cài đặt dữ liệu (Lưu ý: Repo không chứa file dữ liệu thô)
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
*(Các thư viện chính: `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`, `jupyter`)*

## 4. Các kịch bản thực nghiệm
Hệ thống thực nghiệm bám sát đề cương Bài toán Phân loại:
1. **Tiền xử lý:** Loại bỏ cột định danh (`Unnamed: 0`, `id`), điền giá trị thiếu ở `Arrival Delay in Minutes` bằng trung vị (Median), One-Hot Encoding các biến phân loại và chuẩn hóa bằng `StandardScaler`.
2. **Giảm chiều & Trực quan hóa:** So sánh **PCA** và **TruncatedSVD**, khảo sát 4–6 thành phần chính theo phương sai giải thích (Explained Variance), trực quan hóa từng cặp chiều và trích xuất tập dữ liệu giảm còn **1/3 số chiều ban đầu**.
3. **Phân cụm không giám sát:** Bỏ cột nhãn, chạy **K-Means** và **GMM**, đối chiếu cụm với nhãn thực tế bằng Silhouette Score và Adjusted Rand Index (ARI).
4. **Phân loại (Classification):** Chạy 3 mô hình đại diện từ 3 nhóm (**Decision Tree**, **Logistic Regression**, **SVM**) trên:
   * Dữ liệu gốc vs. Dữ liệu đã giảm 1/3 số chiều.
   * 3 tỷ lệ chia Train:Validation gồm `4:1` (80:20), `7:3` (70:30), `6:4` (60:40).
   * Đánh giá Overfitting và áp dụng Regularization.
5. **Chuyển đổi sang Hồi quy (Mục 2.4c):** Sử dụng xác suất dự đoán (`predict_proba`) từ mô hình Logistic Regression làm nhãn liên tục mới, huấn luyện và so sánh 02 mô hình hồi quy (Linear Regression, KNN Regressor) trên dữ liệu gốc và dữ liệu giảm 1/3 chiều.

## 5. Cách chạy chương trình
Chạy tuần tự các Jupyter Notebook trong thư mục `notebooks/` từ `01` đến `04`:
```bash
jupyter notebook
```
Kết quả biểu đồ sẽ tự động được lưu vào `reports/figures/` để phục vụ viết báo cáo.