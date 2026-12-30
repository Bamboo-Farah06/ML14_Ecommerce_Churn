# Streamlit App

Từ thư mục gốc dự án, chạy:

```bash
python -m streamlit run app/app.py
```

Ứng dụng cần `models/churn_model.pkl` và `data/eCommerce-dataset.csv`.

Chức năng:
1. Dự đoán xác suất churn cho một khách hàng.
2. Giải thích ba đặc trưng đóng góp lớn nhất bằng SHAP PermutationExplainer.
3. Mô phỏng chiến dịch giữ chân theo ngân sách và giả định do người dùng nhập.
4. Tải danh sách khách hàng đề xuất dạng CSV.

Đầu vào ngoài miền hợp lệ hoặc cặp Country–City không có trong dữ liệu huấn luyện sẽ bị cảnh báo và không đưa vào dự đoán. Lợi nhuận là ước tính mô phỏng.
