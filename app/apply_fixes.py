
from pathlib import Path
import json
import ast
import sys

ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path.cwd()
NOTEBOOK = ROOT / "notebooks" / "moc3.ipynb"
APP = ROOT / "app" / "app.py"

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

# Patch notebook
require(NOTEBOOK.exists(), f"Không tìm thấy {NOTEBOOK}")
nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))

def cell_source(index):
    return "".join(nb["cells"][index].get("source", []))

def set_cell(index, source):
    nb["cells"][index]["source"] = source.splitlines(keepends=True)

# Cell 30: luôn dùng mô hình vừa hiệu chỉnh ở Cell 29.
s30 = cell_source(30)
old = 'model_cuoi = goi_mo_hinh["model"]'
require(old in s30, "Không tìm thấy dòng model_cuoi cũ ở Cell 30.")
s30 = s30.replace(
    old,
    "# Dùng mô hình vừa hiệu chỉnh ở Cell 29, tránh dùng artifact cũ.\n"
    "model_cuoi = mo_hinh_hieu_chinh"
)
set_cell(30, s30)

# Cell 23: lưu lại bảng Validation sau khi thêm mô hình tuned.
s23 = cell_source(23)
if "Đã cập nhật bảng Validation:" not in s23:
    save_code = '''
from pathlib import Path

thu_muc_hien_tai = Path.cwd().resolve()
thu_muc_goc = None
for thu_muc in [thu_muc_hien_tai, *thu_muc_hien_tai.parents]:
    if (thu_muc / "notebooks").is_dir() and (thu_muc / "README.md").is_file():
        thu_muc_goc = thu_muc
        break

if thu_muc_goc is None:
    raise FileNotFoundError("Không tìm thấy thư mục gốc dự án ML14_Ecommerce_Churn.")

thu_muc_reports = thu_muc_goc / "reports"
thu_muc_reports.mkdir(parents=True, exist_ok=True)
duong_dan_bao_cao = thu_muc_reports / "moc3_validation_results.csv"
bang_ket_qua.to_csv(duong_dan_bao_cao, index=False)
print("Đã cập nhật bảng Validation:", duong_dan_bao_cao.resolve())
'''
    s23 = s23.rstrip() + "\n\n" + save_code.strip() + "\n"
    set_cell(23, s23)

# Cell 33: sửa phần trăm profit curve theo output đã lưu.
s33 = cell_source(33)
s33_new = s33.replace("nhận xét đỉnh 63%", "nhận xét đỉnh 2.5%")
require(s33_new != s33, "Không tìm thấy tiêu đề 63% ở Cell 33.")
set_cell(33, s33_new)

# Cell 47: sửa diễn giải SHAP và bootstrap.
s47_new = '''## 20. Giới hạn cần nêu khi vấn đáp

- Các nhóm tuổi, Membership Years và Lifetime Value trong Mốc 2 là phân tích mô tả; không chứng minh quan hệ nhân quả.
- Quy tắc làm sạch ở Mốc 3 chuyển giá trị ngoài miền đã xác định thành thiếu, không xóa dòng. Các cột khác vẫn cần kiểm tra thêm nếu EDA phát hiện lỗi.
- Mô hình được chọn theo PR-AUC validation; Recall tại ngưỡng 0.5 có thể thấp hơn mô hình khác nên cần nêu rõ đánh đổi.
- Notebook sử dụng Permutation Importance để xếp hạng mức độ quan trọng của đặc trưng. Ứng dụng Streamlit có dùng SHAP PermutationExplainer để giải thích đóng góp của các đặc trưng cho từng dự đoán. SHAP không chứng minh quan hệ nhân quả; kết quả phụ thuộc mẫu nền và số lượt hoán vị.
- Khoảng tin cậy bootstrap của lợi nhuận là khoảng biến thiên của lợi nhuận kỳ vọng mô phỏng theo các giả định về tỷ lệ giữ chân, chi phí ưu đãi và biên lợi nhuận; không phải lợi nhuận thực tế đã thu được.
- Kết quả số thực tế chỉ được xác nhận sau khi chạy notebook từ đầu đến cuối. Không dùng số tham khảo cũ thay cho kết quả mới sau khi thay đổi quy trình.
- Dữ liệu có thể mang tính mô phỏng và chưa phản ánh đầy đủ hành vi thực tế. Khi triển khai cần dữ liệu theo thời gian, theo dõi drift và kiểm chứng chiến dịch bằng A/B testing.
'''
set_cell(47, s47_new)
NOTEBOOK.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")

# Patch Streamlit app
require(APP.exists(), f"Không tìm thấy {APP}")
app = APP.read_text(encoding="utf-8")

app = app.replace(
    'Country = st.text_input(\n                "Quốc gia", value="Vietnam"\n            )',
    'Country = st.text_input(\n                "Quốc gia", value="Australia"\n            )'
)
app = app.replace(
    'City = st.text_input(\n                "Thành phố", value="Ho Chi Minh City"\n            )',
    'City = st.text_input(\n                "Thành phố", value="Adelaide"\n            )'
)

old_predict = '''        try:
            df = df[raw_columns]

            df_da_tao_dac_trung = tao_dac_trung(
                df,
                thong_ke
            )

            xac_suat = mo_hinh.predict_proba(
                df_da_tao_dac_trung
            )[0][1]

        except Exception as e:
            st.error(f"Không thể dự đoán: {e}")
            st.stop()
'''
new_predict = '''        # Kiểm tra dữ liệu trước khi đưa vào mô hình.
        canh_bao = []

        if not 0 <= Age <= 100:
            canh_bao.append("Tuổi phải nằm trong khoảng 0–100.")
        if Membership_Years < 0:
            canh_bao.append("Số năm thành viên không được âm.")

        cac_truong_khong_am = {
            "Login_Frequency": Login_Frequency,
            "Session_Duration_Avg": Session_Duration_Avg,
            "Pages_Per_Session": Pages_Per_Session,
            "Wishlist_Items": Wishlist_Items,
            "Total_Purchases": Total_Purchases,
            "Days_Since_Last_Purchase": Days_Since_Last_Purchase,
            "Customer_Service_Calls": Customer_Service_Calls,
            "Product_Reviews_Written": Product_Reviews_Written,
            "Social_Media_Engagement_Score": Social_Media_Engagement_Score,
            "Mobile_App_Usage": Mobile_App_Usage,
            "Payment_Method_Diversity": Payment_Method_Diversity,
            "Lifetime_Value": Lifetime_Value,
            "Credit_Balance": Credit_Balance,
            "Average_Order_Value": Average_Order_Value,
        }
        for ten_cot, gia_tri in cac_truong_khong_am.items():
            if gia_tri < 0:
                canh_bao.append(f"{ten_cot} không được âm.")

        cac_ty_le = {
            "Cart_Abandonment_Rate": Cart_Abandonment_Rate,
            "Discount_Usage_Rate": Discount_Usage_Rate,
            "Returns_Rate": Returns_Rate,
            "Email_Open_Rate": Email_Open_Rate,
        }
        for ten_cot, gia_tri in cac_ty_le.items():
            if not 0 <= gia_tri <= 100:
                canh_bao.append(f"{ten_cot} phải nằm trong khoảng 0–100.")

        # Ngăn dự đoán với cặp Country–City chưa có trong dữ liệu huấn luyện.
        if DUONG_DAN_DATA.exists():
            try:
                danh_muc = pd.read_csv(DUONG_DAN_DATA, usecols=["Country", "City"])
                cap_quoc_gia_thanh_pho = set(
                    zip(
                        danh_muc["Country"].dropna().astype(str),
                        danh_muc["City"].dropna().astype(str)
                    )
                )
                if (str(Country), str(City)) not in cap_quoc_gia_thanh_pho:
                    canh_bao.append(
                        "Cặp Quốc gia–Thành phố này không có trong dữ liệu huấn luyện. "
                        "Hãy nhập một cặp đã xuất hiện trong dataset."
                    )
            except Exception as e:
                canh_bao.append(f"Không kiểm tra được danh mục Country/City: {e}")

        if canh_bao:
            st.error("Không thực hiện dự đoán vì đầu vào cần được kiểm tra:")
            for loi in canh_bao:
                st.write("- " + loi)
            st.stop()

        try:
            df = df[raw_columns]

            df_da_tao_dac_trung = tao_dac_trung(
                df,
                thong_ke
            )

            xac_suat = mo_hinh.predict_proba(
                df_da_tao_dac_trung
            )[0][1]

        except Exception as e:
            st.error(f"Không thể dự đoán: {e}")
            st.stop()
'''
require(old_predict in app, "Không tìm thấy khối dự đoán cũ trong app.py.")
app = app.replace(old_predict, new_predict)

old_warning = '''        # ==============================
        # CANH BAO DU LIEU
        # ==============================

        canh_bao = []

        if Age > 100:
            canh_bao.append("Tuổi vượt quá 100.")

        if Total_Purchases < 0:
            canh_bao.append("Tổng số lần mua không được âm.")

        if not 0 <= Cart_Abandonment_Rate <= 100:
            canh_bao.append("Tỷ lệ bỏ giỏ hàng nên nằm trong 0–100.")

        if not 0 <= Discount_Usage_Rate <= 100:
            canh_bao.append("Tỷ lệ sử dụng giảm giá nên nằm trong 0–100.")

        if not 0 <= Returns_Rate <= 100:
            canh_bao.append("Tỷ lệ trả hàng nên nằm trong 0–100.")

        if canh_bao:
            st.warning("Cần kiểm tra lại dữ liệu:")

            for loi in canh_bao:
                st.write("- " + loi)


'''
require(old_warning in app, "Không tìm thấy khối cảnh báo cũ trong app.py.")
app = app.replace(old_warning, "")
APP.write_text(app, encoding="utf-8")

# Kiểm tra cú pháp và JSON.
ast.parse(app)
json.loads(NOTEBOOK.read_text(encoding="utf-8"))

# Tạo tài liệu hướng dẫn
(ROOT / "README.md").write_text('''# ML14 – Ecommerce Customer Churn Prediction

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
.venv\\Scripts\\Activate.ps1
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
''', encoding="utf-8")

(ROOT / "app" / "README.md").write_text('''# Streamlit App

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
''', encoding="utf-8")

(ROOT / "models" / "README.md").write_text('''# Model artifact

`churn_model.pkl` là gói mô hình được tạo ở cuối `notebooks/moc3.ipynb`.

Gói gồm:
- `model`: mô hình đã hiệu chỉnh xác suất.
- `thong_ke_tuong_tac`: thống kê dùng để tạo đặc trưng tương tác.
- `raw_columns`: thứ tự cột dữ liệu đầu vào.
- `feature_columns`: thứ tự cột sau feature engineering.

Để tái tạo file, chạy notebook Mốc 3 từ đầu đến cuối và thực thi cell lưu mô hình cuối cùng. Không chỉnh sửa thủ công file pickle; chỉ nạp file tin cậy do nhóm tự tạo.
''', encoding="utf-8")

print("Đã cập nhật notebook, app và README. Đã kiểm tra cú pháp Python và JSON.")
print("Cần chạy lại notebook từ đầu đến cuối và chạy thử Streamlit để xác nhận runtime.")
