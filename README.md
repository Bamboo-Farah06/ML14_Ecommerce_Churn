# ML14 – Ecommerce Customer Churn Prediction

Dự án học máy dự đoán khả năng khách hàng rời bỏ (churn) và mô phỏng chiến dịch giữ chân khách hàng.

## Cấu trúc
- `data/`: dữ liệu và hướng dẫn tải dữ liệu.
- `notebooks/moc2.ipynb`: EDA và kiểm tra chất lượng dữ liệu.
- `notebooks/moc3.ipynb`: tiền xử lý, huấn luyện, đánh giá, phân tích lỗi và lợi nhuận.
- `models/churn_model.pkl`: mô hình đã hiệu chỉnh và metadata.
- `app/app.py`: ứng dụng Streamlit.
- `reports/`: bảng kết quả và báo cáo.

## Chuẩn bị dữ liệu
Tải dataset theo `data/README.md` và đặt tên `eCommerce-dataset.csv` trong `data/`. Dataset không được đưa lên GitHub theo cấu hình `.gitignore`.

## Cài đặt
Khuyến nghị Python 3.11 hoặc 3.12:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Chạy ứng dụng
Chạy từ thư mục gốc dự án:

```bash
python -m streamlit run app/app.py
```

Ứng dụng cần `models/churn_model.pkl` và `data/eCommerce-dataset.csv`.

## Chức năng
- Dự đoán xác suất churn.
- Giải thích ba đặc trưng đóng góp lớn nhất bằng SHAP PermutationExplainer.
- Mô phỏng chiến dịch giữ chân theo ngân sách, chi phí ưu đãi, tỷ lệ giữ chân và biên lợi nhuận giả định.
- Xuất danh sách khách hàng đề xuất dạng CSV.

## Lưu ý
Lợi nhuận là ước tính mô phỏng, không phải lợi nhuận thực tế. SHAP giải thích đóng góp vào dự đoán, không chứng minh nhân quả. Cần dữ liệu theo thời gian và A/B testing trước khi triển khai thực tế.
