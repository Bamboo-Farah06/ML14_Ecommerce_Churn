# Model artifact

`churn_model.pkl` là gói mô hình được tạo ở cuối `notebooks/moc3.ipynb`.

Gói gồm:
- `model`: mô hình đã hiệu chỉnh xác suất.
- `thong_ke_tuong_tac`: thống kê dùng để tạo đặc trưng tương tác.
- `raw_columns`: thứ tự cột dữ liệu đầu vào.
- `feature_columns`: thứ tự cột sau feature engineering.

Để tái tạo file, chạy notebook Mốc 3 từ đầu đến cuối và thực thi cell lưu mô hình cuối cùng. Không chỉnh sửa thủ công file pickle; chỉ nạp file tin cậy do nhóm tự tạo.
