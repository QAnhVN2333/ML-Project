# Hướng dẫn Phối hợp & Quy tắc Git (Nhóm 3 người)

## 1. Phân chia sở hữu file (Tránh sửa đè lên nhau)
* **Ngô Quang Anh:** Chịu trách nhiệm chính `src/preprocessing.py`, `notebook/01_eda_preprocessing.ipynb` và `notebook/03a_decision_tree.ipynb`.
* **Mai Công:** Chịu trách nhiệm chính `src/dim_reduction.py`, `notebook/02a_dim_reduction.ipynb`, `notebook/03b_logistic_regression.ipynb` và `notebook/04_regression_conversion.ipynb`.
* **Hoàng Gia Bảo:** Chịu trách nhiệm chính `src/clustering.py`, `notebook/02b_clustering.ipynb`, `notebook/03c_svm.ipynb` và tổng hợp bảng so sánh cuối cùng.
* **Dùng chung:** `src/constants.py` và `src/evaluation.py` là hợp đồng chung; notebook tích hợp `02_dim_reduction_clustering.ipynb` và `03_classification_models.ipynb` do một thành viên được nhóm chỉ định cập nhật để tránh sửa đồng thời.

## 2. Quy trình làm việc với Git (Git Workflow)
Tuyệt đối **KHÔNG push trực tiếp lên nhánh `main`**. Thực hiện theo các bước sau:

1. Kéo code mới nhất trước khi làm việc:
   ```bash
   git checkout main
   git pull origin main
   ```
2. Tạo nhánh riêng cho nhiệm vụ của mình:
   ```bash
   git checkout -b feat/ten-nhiem-vu   # Ví dụ: feat/pca-svd, feat/svm-model
   ```
3. Code, test chạy không lỗi, sau đó commit rõ ràng:
   ```bash
   git add .
   git commit -m "feat(svm): chạy thực nghiệm SVM trên 3 tỷ lệ chia và vẽ ROC"
   git push origin feat/ten-nhiem-vu
   ```
4. Lên GitHub tạo **Pull Request (PR)** vào nhánh `main`, nhắn vào nhóm chat để các bạn còn lại review và nhấn Merge.

## 3. Mẹo tránh xung đột file Jupyter Notebook (`.ipynb`)
* File `.ipynb` lưu cả kết quả ảnh dưới dạng text JSON rất dài, nếu 2 người cùng sửa 1 file `.ipynb` sẽ cực kỳ khó merge.
* **Quy tắc:** 
  * Các hàm xử lý chung viết vào thư mục `src/*.py`.
  * Mỗi thành viên sửa notebook riêng trong thư mục `notebook/`, ví dụ `03a_decision_tree.ipynb`, `03b_logistic_regression.ipynb`, `03c_svm.ipynb`; sau đó người được chỉ định mới gộp bảng số liệu vào notebook tích hợp.
  * Nhớ **Clear All Outputs** trước khi commit nếu không cần giữ ảnh output bên trong notebook (ảnh đẹp đã được lưu tự động vào `reports/figures/`).