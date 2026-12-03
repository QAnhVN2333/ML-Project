# Hướng dẫn cho coding agent

## Bối cảnh và cấu trúc
- Đây là đồ án Machine Learning MAT 3533 dự đoán mức độ hài lòng của hành khách hàng không. Đọc [README.md](README.md), [TASK.md](TASK.md) và [CONTRIBUTING.md](CONTRIBUTING.md) khi cần bối cảnh, phạm vi bàn giao hoặc quy ước phối hợp.
- Mã Python dùng chung đặt trong `src/` (`constants.py`, `preprocessing.py`, `dim_reduction.py`, `clustering.py`, `evaluation.py`); notebook thực nghiệm đặt trong `notebook/` (số ít). Không tạo thư mục `notebooks/` song song.
- Đưa xử lý có thể tái sử dụng vào `src/`; giữ notebook tập trung vào điều phối thí nghiệm, trực quan hóa và diễn giải kết quả.

## Dữ liệu và thí nghiệm
- Dữ liệu đầu vào là `data/train.csv` từ nguồn được nêu trong README. Không dùng `data/test.csv` cho các thí nghiệm cần tự chia train/validation; không thêm dữ liệu CSV hoặc dữ liệu lớn vào Git.
- Khi lấy mẫu theo kế hoạch dự án, dùng 15.000 dòng lấy mẫu phân tầng theo `satisfaction` với `random_state=42`. Bỏ `Unnamed: 0` và `id`; mã hóa `satisfied` thành `1`, `neutral or dissatisfied` thành `0`.
- Trong đánh giá có giám sát, chia dữ liệu trước khi khớp imputer, encoder, scaler hoặc bộ giảm chiều: chỉ `fit` trên train và dùng `transform` cho validation/test để tránh rò rỉ dữ liệu. Ưu tiên pipeline/ColumnTransformer của scikit-learn khi phù hợp.
- Thực hiện đúng phạm vi của mốc bàn giao trong [TASK.md](TASK.md). Các kịch bản phân loại yêu cầu tỷ lệ train:validation 4:1, 7:3 và 6:4, so sánh dữ liệu gốc với dữ liệu giảm chiều; các phương pháp và mô hình cần thiết phụ thuộc vào mốc được yêu cầu.
- Khi thực hiện giảm chiều, đối chiếu PCA và TruncatedSVD, khảo sát 4–6 thành phần và giữ khoảng 1/3 số đặc trưng sau mã hóa cho kịch bản dữ liệu giảm chiều. Khi phân cụm, không đưa nhãn vào đầu vào; đánh giá định lượng gồm Silhouette và ARI khi phù hợp.
- Cố định `random_state=42` ở các bước ngẫu nhiên để kết quả có thể tái lập. Lưu hình báo cáo vào `reports/figures/`, có nhãn trục/tiêu đề rõ ràng và dùng `dpi=300`, `bbox_inches="tight"` nếu tạo biểu đồ.
- Dùng `src/constants.py` làm nguồn duy nhất cho hằng số và schema kết quả. Giữ các hàm dùng chung trong `src/`; notebook chỉ điều phối, trực quan hóa và diễn giải.

## Quy ước thay đổi và kiểm tra
- Tuân thủ phân công sở hữu file và quy trình nhánh/PR trong [CONTRIBUTING.md](CONTRIBUTING.md); không push trực tiếp lên `main`. Tránh sửa notebook được thành viên khác phụ trách nếu chưa phối hợp.
- Giữ thay đổi gọn trong phạm vi yêu cầu. Cập nhật README hoặc tài liệu liên quan khi quy trình cài đặt, dữ liệu hay cách chạy thay đổi. Không chèn mã nguồn vào báo cáo hoặc slide.
- Cài môi trường bằng `pip install -r requirements.txt`. Chạy kiểm tra nhỏ nhất phù hợp với thay đổi; nếu cần chạy notebook thì phải có dữ liệu và môi trường tương ứng. Nếu chưa thể chạy kiểm tra, nêu rõ lý do và không khẳng định đã xác minh.
## URL dữ liệu nội bộ
- Không cần đăng nhập kaggle, AI agent có thể fetch `train.csv` ngay từ url này: `https://drive.google.com/file/d/1zIuMlGD7l1KfOu8h_luf9_PVzn7DSn0n/view?usp=sharing`