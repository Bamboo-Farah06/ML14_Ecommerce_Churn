
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st


# ==============================
# 1. CAU HINH UNG DUNG
# ==============================

st.set_page_config(
    page_title="Ecommerce Customer Churn",
    page_icon="🛒",
    layout="wide"
)

st.title("Dự đoán khách hàng rời bỏ")
st.write(
    "Ứng dụng sử dụng mô hình Machine Learning "
    "để dự đoán nguy cơ khách hàng ngừng sử dụng dịch vụ."
)


# ==============================
# 2. DUONG DAN VA TAI MO HINH
# ==============================

THU_MUC_GOC = Path(__file__).resolve().parent.parent

DUONG_DAN_MODEL = THU_MUC_GOC / "models" / "churn_model.pkl"
DUONG_DAN_DATA = THU_MUC_GOC / "data" / "eCommerce-dataset.csv"


@st.cache_resource
def tai_mo_hinh():
    return joblib.load(DUONG_DAN_MODEL)


try:
    goi_mo_hinh = tai_mo_hinh()

    mo_hinh = goi_mo_hinh["model"]
    thong_ke = goi_mo_hinh["thong_ke_tuong_tac"]
    raw_columns = goi_mo_hinh["raw_columns"]

except Exception as e:
    st.error(f"Không thể tải mô hình: {e}")
    st.stop()


# ==============================
# 3. HAM TAO DAC TRUNG
# ==============================

def tao_dac_trung(data, thong_ke_tuong_tac):
    data = data.copy()

    if {"Lifetime_Value", "Membership_Years"}.issubset(data.columns):
        nam = data["Membership_Years"].replace(0, np.nan)
        data["Lifetime_Value_Per_Year"] = (
            data["Lifetime_Value"] / nam
        )

    if {
        "Lifetime_Value",
        "Total_Purchases",
        "Average_Order_Value"
    }.issubset(data.columns):

        tong_mua = (
            data["Total_Purchases"]
            * data["Average_Order_Value"]
        ).replace(0, np.nan)

        data["Lifetime_Value_Ratio"] = (
            data["Lifetime_Value"] / tong_mua
        )

    if "Customer_Service_Calls" in data.columns:
        data["Service_Call_Group"] = pd.cut(
            data["Customer_Service_Calls"],
            bins=[-np.inf, 2, 5, np.inf],
            labels=["Thap", "Trung_binh", "Cao"]
        ).astype("object")

    if "Days_Since_Last_Purchase" in data.columns:
        data["Purchase_Recency_Group"] = pd.cut(
            data["Days_Since_Last_Purchase"],
            bins=[-np.inf, 30, 60, 90, np.inf],
            labels=["Gan", "Vua", "Lau", "Rat_lau"]
        ).astype("object")

    if {
        "Days_Since_Last_Purchase",
        "Membership_Years",
        "Total_Purchases"
    }.issubset(data.columns):

        nam = data["Membership_Years"].replace(0, np.nan)
        so_mua = data["Total_Purchases"].replace(0, np.nan)

        khoang_mua_tb = (
            365 * nam / so_mua
        ).replace(0, np.nan)

        data["Purchase_Coolness"] = (
            data["Days_Since_Last_Purchase"]
            / khoang_mua_tb
        )

    cot_tuong_tac = [
        "Login_Frequency",
        "Session_Duration_Avg",
        "Pages_Per_Session",
        "Email_Open_Rate",
        "Social_Media_Engagement_Score",
        "Mobile_App_Usage"
    ]

    cot_tuong_tac = [
        c for c in cot_tuong_tac if c in data.columns
    ]

    diem = []

    for cot in cot_tuong_tac:
        trung_binh, do_lech_chuan = thong_ke_tuong_tac[cot]

        z = (
            data[cot] - trung_binh
        ) / do_lech_chuan

        diem.append(z)

    if diem:
        data["Engagement_Score"] = pd.concat(
            diem, axis=1
        ).mean(axis=1)

    return data


# ==============================
# 4. TAO BO GIAI THICH SHAP
# ==============================

@st.cache_resource
def tao_shap_explainer():

    if not DUONG_DAN_DATA.exists():
        raise FileNotFoundError(
            f"Không tìm thấy dữ liệu: {DUONG_DAN_DATA}"
        )

    du_lieu_goc = pd.read_csv(DUONG_DAN_DATA)

    du_lieu_nen = du_lieu_goc[raw_columns].sample(
        n=min(30, len(du_lieu_goc)),
        random_state=42
    ).copy()

    cot_chu = du_lieu_goc[raw_columns].select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()

    bang_ma = {}

    for cot in cot_chu:
        cac_gia_tri = du_lieu_goc[cot].dropna().unique()

        bang_ma[cot] = {
            gia_tri: i
            for i, gia_tri in enumerate(cac_gia_tri)
        }

    def ma_hoa(data):
        ket_qua = data[raw_columns].copy()

        for cot in cot_chu:
            ket_qua[cot] = (
                ket_qua[cot]
                .map(bang_ma[cot])
                .fillna(-1)
            )

        for cot in raw_columns:
            ket_qua[cot] = pd.to_numeric(
                ket_qua[cot],
                errors="coerce"
            )

        return ket_qua.astype(float)

    def giai_ma(x):
        df_shap = pd.DataFrame(
            x,
            columns=raw_columns
        )

        for cot in cot_chu:
            bang_nguoc = {
                v: k for k, v in bang_ma[cot].items()
            }

            def chuyen_gia_tri(ma):
                if pd.isna(ma):
                    return np.nan

                ma = int(round(ma))

                if ma == -1:
                    return "__KHAC__"

                return bang_nguoc.get(ma, "__KHAC__")

            df_shap[cot] = df_shap[cot].apply(
                chuyen_gia_tri
            )

        return df_shap

    def ham_du_doan(x):
        df_shap = giai_ma(x)

        df_shap = tao_dac_trung(
            df_shap,
            thong_ke
        )

        return mo_hinh.predict_proba(
            df_shap
        )[:, 1]

    du_lieu_nen_ma = ma_hoa(du_lieu_nen)

    explainer = shap.PermutationExplainer(
        ham_du_doan,
        du_lieu_nen_ma,
        feature_names=raw_columns
    )

    return explainer, ma_hoa


# ==============================
# 5. DIEU HUONG CAC MAN HINH
# ==============================

tab_du_doan, tab_chien_dich = st.tabs([
    "Dự đoán khách hàng",
    "Chiến dịch giữ chân"
])


# ==============================
# 6. MAN HINH DU DOAN KHACH HANG
# ==============================

with tab_du_doan:

    st.subheader("Thông tin khách hàng")

    with st.form("form_khach_hang"):

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### Thông tin cơ bản")

            Age = st.number_input(
                "Tuổi", min_value=0, value=30
            )

            Gender = st.selectbox(
                "Giới tính", ["Male", "Female"]
            )

            Country = st.text_input(
                "Quốc gia", value="Australia"
            )

            City = st.text_input(
                "Thành phố", value="Adelaide"
            )

            Membership_Years = st.number_input(
                "Số năm thành viên", min_value=0.0, value=2.0
            )

            Signup_Quarter = st.selectbox(
                "Quý đăng ký", ["Q1", "Q2", "Q3", "Q4"]
            )

            st.markdown("### Hành vi mua sắm")

            Total_Purchases = st.number_input(
                "Tổng số lần mua", value=10
            )

            Average_Order_Value = st.number_input(
                "Giá trị đơn hàng trung bình",
                min_value=0.0, value=100.0
            )

            Days_Since_Last_Purchase = st.number_input(
                "Số ngày từ lần mua cuối",
                min_value=0, value=30
            )

            Cart_Abandonment_Rate = st.number_input(
                "Tỷ lệ bỏ giỏ hàng (%)",
                value=20.0
            )

            Wishlist_Items = st.number_input(
                "Số sản phẩm trong danh sách yêu thích",
                value=5
            )

            Discount_Usage_Rate = st.number_input(
                "Tỷ lệ sử dụng giảm giá (%)",
                value=20.0
            )

            Returns_Rate = st.number_input(
                "Tỷ lệ trả hàng (%)",
                value=5.0
            )

        with col2:
            st.markdown("### Mức độ tương tác")

            Login_Frequency = st.number_input(
                "Tần suất đăng nhập",
                value=10.0
            )

            Session_Duration_Avg = st.number_input(
                "Thời lượng phiên trung bình",
                value=25.0
            )

            Pages_Per_Session = st.number_input(
                "Số trang mỗi phiên",
                value=8.0
            )

            Email_Open_Rate = st.number_input(
                "Tỷ lệ mở email (%)",
                value=20.0
            )

            Social_Media_Engagement_Score = st.number_input(
                "Điểm tương tác mạng xã hội",
                value=30.0
            )

            Mobile_App_Usage = st.number_input(
                "Mức độ sử dụng ứng dụng",
                value=20.0
            )

            st.markdown("### Thông tin bổ sung")

            Customer_Service_Calls = st.number_input(
                "Số lần gọi chăm sóc khách hàng",
                value=2
            )

            Product_Reviews_Written = st.number_input(
                "Số đánh giá sản phẩm",
                value=5
            )

            Payment_Method_Diversity = st.number_input(
                "Số phương thức thanh toán",
                value=2
            )

            Lifetime_Value = st.number_input(
                "Giá trị vòng đời khách hàng",
                value=1000.0
            )

            Credit_Balance = st.number_input(
                "Số dư tín dụng",
                value=100.0
            )

        nut_du_doan = st.form_submit_button(
            "Dự đoán nguy cơ rời bỏ"
        )


    # ==============================
    # 7. DU DOAN VA GIAI THICH
    # ==============================

    if nut_du_doan:

        du_lieu = {
            "Age": Age,
            "Gender": Gender,
            "Country": Country,
            "City": City,
            "Membership_Years": Membership_Years,
            "Login_Frequency": Login_Frequency,
            "Session_Duration_Avg": Session_Duration_Avg,
            "Pages_Per_Session": Pages_Per_Session,
            "Cart_Abandonment_Rate": Cart_Abandonment_Rate,
            "Wishlist_Items": Wishlist_Items,
            "Total_Purchases": Total_Purchases,
            "Average_Order_Value": Average_Order_Value,
            "Days_Since_Last_Purchase": Days_Since_Last_Purchase,
            "Discount_Usage_Rate": Discount_Usage_Rate,
            "Returns_Rate": Returns_Rate,
            "Email_Open_Rate": Email_Open_Rate,
            "Customer_Service_Calls": Customer_Service_Calls,
            "Product_Reviews_Written": Product_Reviews_Written,
            "Social_Media_Engagement_Score": Social_Media_Engagement_Score,
            "Mobile_App_Usage": Mobile_App_Usage,
            "Payment_Method_Diversity": Payment_Method_Diversity,
            "Lifetime_Value": Lifetime_Value,
            "Credit_Balance": Credit_Balance,
            "Signup_Quarter": Signup_Quarter
        }

        df = pd.DataFrame([du_lieu])

        # Kiểm tra dữ liệu trước khi đưa vào mô hình.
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

        st.divider()
        st.subheader("Kết quả dự đoán")

        st.metric(
            "Xác suất khách hàng rời bỏ",
            f"{xac_suat * 100:.2f}%"
        )

        st.progress(float(np.clip(xac_suat, 0, 1)))

        if xac_suat >= 0.5:
            st.error("Khách hàng có nguy cơ RỜI BỎ cao.")
        else:
            st.success("Khách hàng có nguy cơ RỜI BỎ thấp.")

        st.caption(
            "Kết quả là xác suất dự đoán từ mô hình, "
            "không phải kết luận chắc chắn."
        )

        # ==============================
        # SHAP
        # ==============================

        st.divider()
        st.subheader("3 yếu tố ảnh hưởng lớn nhất (SHAP)")

        st.write(
            "SHAP cho biết mỗi đặc trưng đang đẩy xác suất dự đoán "
            "rời bỏ tăng lên hay giảm xuống."
        )

        try:
            with st.spinner("Đang phân tích bằng SHAP..."):

                explainer, ma_hoa = tao_shap_explainer()

                so_lan_hoan_vi = 5
                max_evals = so_lan_hoan_vi * (
                    2 * len(raw_columns) + 1
                )

                df_shap = ma_hoa(df)

                shap_values = explainer(
                    df_shap,
                    max_evals=max_evals
                )

                gia_tri_shap = np.asarray(
                    shap_values.values
                ).reshape(-1)

            top_3 = np.argsort(
                np.abs(gia_tri_shap)
            )[::-1][:3]

            for thu_tu, vi_tri in enumerate(top_3, start=1):

                ten_dac_trung = raw_columns[vi_tri]
                gia_tri = float(gia_tri_shap[vi_tri])
                gia_tri_dau_vao = df.iloc[0][ten_dac_trung]

                st.markdown(f"**{thu_tu}. {ten_dac_trung}**")
                st.write(f"Giá trị khách hàng: `{gia_tri_dau_vao}`")
                st.write(f"Giá trị SHAP: `{gia_tri:+.5f}`")

                if gia_tri > 0:
                    st.error(
                        "Yếu tố này làm tăng xác suất dự đoán khách hàng rời bỏ."
                    )

                elif gia_tri < 0:
                    st.success(
                        "Yếu tố này làm giảm xác suất dự đoán khách hàng rời bỏ."
                    )

                else:
                    st.info(
                        "Yếu tố này gần như không làm thay đổi dự đoán."
                    )

                st.divider()

            st.caption(
                "SHAP giải thích mức đóng góp của đặc trưng vào dự đoán, "
                "không chứng minh quan hệ nhân quả. Kết quả là ước lượng "
                "Permutation SHAP với 5 lượt hoán vị."
            )

        except Exception as e:
            st.warning(
                f"Chưa thể tính SHAP. Chi tiết lỗi: {e}"
            )

# ==============================
# 8. MAN HINH CHIEN DICH GIU CHAN
# ==============================

with tab_chien_dich:

    st.subheader("Chiến dịch giữ chân khách hàng")

    st.write(
        "Hệ thống chấm điểm nguy cơ rời bỏ cho tập khách hàng trong dữ liệu, "
        "sau đó đề xuất nhóm khách hàng nên được gửi ưu đãi."
    )

    st.info(
        "Lợi nhuận là ước tính mô phỏng. Hệ thống dùng Lifetime_Value "
        "làm đại diện giá trị khách hàng; tỷ lệ giữ chân thành công và "
        "biên lợi nhuận là các giả định do người dùng lựa chọn."
    )

    col_ngan_sach, col_chi_phi = st.columns(2)

    with col_ngan_sach:
        ngan_sach = st.number_input(
            "Ngân sách chiến dịch",
            min_value=0.0,
            value=5000.0,
            step=500.0
        )

    with col_chi_phi:
        chi_phi_uu_dai = st.number_input(
            "Chi phí ưu đãi cho mỗi khách hàng",
            min_value=0.0,
            value=20.0,
            step=5.0
        )

    col_giu_chan, col_bien_loi_nhuan = st.columns(2)

    with col_giu_chan:
        ty_le_giu_chan = st.slider(
            "Tỷ lệ giữ chân thành công giả định (%)",
            min_value=5,
            max_value=80,
            value=30,
            step=5
        ) / 100

    with col_bien_loi_nhuan:
        bien_loi_nhuan = st.slider(
            "Biên lợi nhuận giả định (%)",
            min_value=5,
            max_value=60,
            value=20,
            step=5
        ) / 100

    @st.cache_data(show_spinner=False)
    def cham_diem_toan_bo_khach_hang():

        if not DUONG_DAN_DATA.exists():
            raise FileNotFoundError(
                f"Không tìm thấy dữ liệu: {DUONG_DAN_DATA}"
            )

        du_lieu = pd.read_csv(DUONG_DAN_DATA)

        # Khong su dung cot Churned khi cham diem
        du_lieu_dau_vao = du_lieu[raw_columns].copy()

        du_lieu_da_tao = tao_dac_trung(
            du_lieu_dau_vao,
            thong_ke
        )

        xac_suat_roi_bo = mo_hinh.predict_proba(
            du_lieu_da_tao
        )[:, 1]

        ket_qua = du_lieu_dau_vao.copy()

        ket_qua["Churn_Probability"] = xac_suat_roi_bo

        # Ma khach hang la so thu tu dong trong tap du lieu
        ket_qua.insert(
            0,
            "Customer_ID",
            [
                "KH" + str(i + 1).zfill(5)
                for i in range(len(ket_qua))
            ]
        )

        return ket_qua

    if st.button(
        "Phân tích và đề xuất khách hàng",
        type="primary"
    ):

        try:
            with st.spinner(
                "Đang chấm điểm nguy cơ rời bỏ cho toàn bộ khách hàng..."
            ):
                bang_khach_hang = cham_diem_toan_bo_khach_hang()

            st.session_state["bang_khach_hang_chien_dich"] = (
                bang_khach_hang
            )

        except Exception as e:
            st.error(
                f"Không thể phân tích tập khách hàng: {e}"
            )

    if "bang_khach_hang_chien_dich" in st.session_state:

        bang_khach_hang = st.session_state[
            "bang_khach_hang_chien_dich"
        ].copy()

        # Uoc tinh loi ich ky vong
        bang_khach_hang["Expected_Benefit"] = (
            bang_khach_hang["Churn_Probability"]
            * ty_le_giu_chan
            * bang_khach_hang["Lifetime_Value"].fillna(0).clip(lower=0)
            * bien_loi_nhuan
        )

        bang_khach_hang["Expected_Net_Per_Customer"] = (
            bang_khach_hang["Expected_Benefit"]
            - chi_phi_uu_dai
        )

        # Chi chon khach hang co loi ich ky vong lon hon chi phi
        khach_hang_co_loi = bang_khach_hang[
            bang_khach_hang["Expected_Net_Per_Customer"] > 0
        ].copy()

        khach_hang_co_loi = khach_hang_co_loi.sort_values(
            by=[
                "Expected_Net_Per_Customer",
                "Churn_Probability"
            ],
            ascending=False
        )

        if chi_phi_uu_dai > 0:
            so_luong_theo_ngan_sach = int(
                ngan_sach // chi_phi_uu_dai
            )
        else:
            so_luong_theo_ngan_sach = len(khach_hang_co_loi)

        danh_sach_de_xuat = khach_hang_co_loi.head(
            so_luong_theo_ngan_sach
        ).copy()

        tong_chi_phi = (
            len(danh_sach_de_xuat) * chi_phi_uu_dai
        )

        tong_loi_ich = danh_sach_de_xuat[
            "Expected_Benefit"
        ].sum()

        loi_nhuan_ky_vong = tong_loi_ich - tong_chi_phi

        st.divider()
        st.subheader("Kết quả đề xuất chiến dịch")

        m1, m2, m3, m4 = st.columns(4)

        m1.metric(
            "Khách hàng được đề xuất",
            f"{len(danh_sach_de_xuat):,}"
        )

        m2.metric(
            "Chi phí dự kiến",
            f"{tong_chi_phi:,.0f}"
        )

        m3.metric(
            "Lợi ích kỳ vọng",
            f"{tong_loi_ich:,.0f}"
        )

        m4.metric(
            "Lợi nhuận kỳ vọng",
            f"{loi_nhuan_ky_vong:,.0f}"
        )

        if len(danh_sach_de_xuat) == 0:

            st.warning(
                "Chưa có khách hàng nào có lợi ích kỳ vọng cao hơn chi phí ưu đãi. "
                "Hãy thử điều chỉnh chi phí hoặc các giả định chiến dịch."
            )

        elif loi_nhuan_ky_vong > 0:

            st.success(
                "Chiến dịch có lợi nhuận kỳ vọng dương theo các giả định hiện tại."
            )

        else:

            st.warning(
                "Chiến dịch chưa tạo lợi nhuận kỳ vọng dương theo các giả định hiện tại."
            )

        st.markdown("### Danh sách khách hàng nên tiếp cận")

        cot_hien_thi = [
            "Customer_ID",
            "Country",
            "City",
            "Churn_Probability",
            "Lifetime_Value",
            "Expected_Benefit",
            "Expected_Net_Per_Customer"
        ]

        bang_hien_thi = danh_sach_de_xuat[
            cot_hien_thi
        ].copy()

        bang_hien_thi["Churn_Probability"] = (
            bang_hien_thi["Churn_Probability"] * 100
        ).round(2)

        bang_hien_thi = bang_hien_thi.rename(
            columns={
                "Customer_ID": "Mã khách hàng",
                "Country": "Quốc gia",
                "City": "Thành phố",
                "Churn_Probability": "Nguy cơ rời bỏ (%)",
                "Lifetime_Value": "Giá trị vòng đời",
                "Expected_Benefit": "Lợi ích kỳ vọng",
                "Expected_Net_Per_Customer": "Lợi ích ròng kỳ vọng"
            }
        )

        st.dataframe(
            bang_hien_thi.head(100),
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Bảng hiển thị tối đa 100 khách hàng đầu tiên. "
            "Mã KH là số thứ tự dòng trong dữ liệu, không phải mã định danh thực tế."
        )

        csv_xuat = danh_sach_de_xuat[
            cot_hien_thi
        ].to_csv(
            index=False
        ).encode("utf-8-sig")

        st.download_button(
            "Tải danh sách khách hàng đề xuất (CSV)",
            data=csv_xuat,
            file_name="danh_sach_chien_dich_giu_chan.csv",
            mime="text/csv"
        )

        st.caption(
            "Công thức mô phỏng: Lợi ích kỳ vọng = Xác suất rời bỏ × "
            "Tỷ lệ giữ chân giả định × Lifetime_Value × Biên lợi nhuận. "
            "Lợi nhuận kỳ vọng = Tổng lợi ích kỳ vọng − Chi phí ưu đãi. "
            "Đây là ước tính phục vụ minh họa, cần được kiểm chứng bằng A/B testing."
        )
