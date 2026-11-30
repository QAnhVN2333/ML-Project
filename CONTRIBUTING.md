# Hướng dẫn Phối hợp & Quy tắc Git (Nhóm 3 người)

## 1. Phân chia sở hữu file (Tránh sửa đè lên nhau)
* **Bạn A:** Chịu trách nhiệm chính file `src/preprocessing.py` và `notebooks/01_eda_preprocessing.ipynb`, phần model `DecisionTree` trong `03_classification_models.ipynb`.
* **Bạn B:** Chịu trách nhiệm chính file `src/dim_reduction.py`, `notebooks/02_dim_reduction_clustering.ipynb` (phần Giảm chiều), phần `LogisticRegression` trong `03` và toàn bộ `04_regression_conversion.ipynb`.
* **Bạn C:** Chịu trách nhiệm chính file `src/clustering.py`, phần Phân cụm trong `02`, phần `SVM` trong `03` và tổng hợp bảng so sánh cuối cùng.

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
  * Nếu chưa tới lượt tổng hợp, có thể tạo notebook tạm (ví dụ `03a_decision_tree.ipynb`, `03b_logistic.ipynb`, `03c_svm.ipynb`) rồi sau đó mới gộp bảng số liệu cuối cùng.
  * Nhớ **Clear All Outputs** trước khi commit nếu không cần giữ ảnh output bên trong notebook (ảnh đẹp đã được lưu tự động vào `reports/figures/`).