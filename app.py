import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# Cấu hình trang
st.set_page_config(
    page_title="Dự đoán giá xe ô tô",
    page_icon="🚗",
    layout="wide"
)

# CSS tùy chỉnh
st.markdown("""
    <style>
    .main {
        background-color: #f5f5f5;
    }
    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        height: 3em;
        border-radius: 10px;
        font-size: 16px;
        font-weight: bold;
    }
    .stButton>button:hover {
        background-color: #45a049;
    }
    h1 {
        color: #2c3e50;
    }
    .result-box {
        padding: 20px;
        border-radius: 10px;
        background-color: white;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin-top: 20px;
    }
    </style>
""", unsafe_allow_html=True)

# Tiêu đề
st.title("🚗 Dự đoán giá xe ô tô")
st.markdown("---")

# Load mô hình
@st.cache_resource
def load_model():
    model_path = os.path.join("model", "best_model.pkl")
    if os.path.exists(model_path):
        try:
            return joblib.load(model_path)
        except Exception as e:
            st.error(f"⚠️ Lỗi khi load mô hình: {str(e)}")
            st.warning("""
            **Nguyên nhân:** Không tương thích phiên bản scikit-learn.
            
            **Giải pháp:** Chạy lệnh sau trong terminal:
            ```bash
            pip install scikit-learn==1.6.1 --force-reinstall
            ```
            Sau đó refresh lại trang này.
            """)
            return None
    else:
        st.error(f"Không tìm thấy file mô hình tại: {model_path}")
        st.info("Vui lòng đảm bảo file mô hình có trong thư mục model/")
        return None

model = load_model()

# Định nghĩa các giá trị có thể có cho mỗi trường
CATEGORIES = ['honda', 'toyota', 'mazda', 'hyundai', 'kia', 'ford', 'mitsubishi', 
              'mercedes-benz', 'bmw', 'audi', 'lexus', 'volvo', 'land rover', 
              'porsche', 'volkswagen', 'nissan', 'chevrolet', 'suzuki', 'isuzu',
              'peugeot', 'vinfast', 'subaru', 'jeep', 'mini', 'mg', 'renault']

XUAT_XU = ['Nhập khẩu', 'Trong nước']

KIEU_DANG = ['Sedan', 'SUV', 'MPV', 'Crossover', 'Hatchback', 'Bán tải', 
             'Coupe', 'Minivan', 'Wagon', 'Convertible']

HOP_SO = ['Số tự động', 'Số sàn']

NHIEN_LIEU = ['Máy xăng', 'Máy dầu', 'Hybrid', 'Điện']

CITIES = ['Hà Nội', 'Tp.HCM', 'Hải Phòng', 'Đà Nẵng', 'Cần Thơ', 'Bình Dương',
          'Đồng Nai', 'Nghệ An', 'Thanh Hóa', 'Quảng Ninh', 'Hải Dương',
          'Bắc Ninh', 'Vĩnh Phúc', 'Thái Nguyên', 'Nam Định', 'Ninh Bình',
          'Lạng Sơn', 'Hưng Yên', 'Hà Nam', 'Phú Thọ', 'Lào Cai', 'Bắc Giang',
          'Quảng Bình', 'Huế', 'Quảng Ngãi', 'Bình Định', 'Phú Yên', 'Khánh Hòa',
          'Gia Lai', 'Kon Tum', 'Đắk Lắk', 'Lâm Đồng', 'Bà Rịa - Vũng Tàu',
          'Long An', 'Tiền Giang', 'Bến Tre', 'Trà Vinh', 'Vĩnh Long', 'Đồng Tháp',
          'An Giang', 'Kiên Giang', 'Cà Mau', 'Bạc Liêu', 'Sóc Trăng', 'Hậu Giang']

SEGMENTS = ['mass', 'luxury']

# Tạo layout 2 cột
col1, col2 = st.columns(2)

with col1:
    st.subheader("📋 Thông tin xe")
    
    # Category (Hãng xe)
    category = st.selectbox(
        "Hãng xe",
        options=sorted(CATEGORIES),
        index=sorted(CATEGORIES).index('honda')
    )
    
    # Model/Line
    line = st.text_input(
        "Dòng xe",
        value="Civic",
        help="Ví dụ: Civic, Camry, CX-5, Tucson, v.v."
    )
    
    # Năm sản xuất -> Age
    current_year = 2026
    nam_sx = st.slider(
        "Năm sản xuất",
        min_value=1990,
        max_value=current_year,
        value=2024,
        step=1
    )
    age = current_year - nam_sx
    
    # Km đã đi
    km = st.number_input(
        "Số km đã đi",
        min_value=0,
        max_value=500000,
        value=34000,
        step=1000,
        help="Nhập số km xe đã chạy"
    )
    
    # Xuất xứ
    xuat_xu = st.selectbox(
        "Xuất xứ",
        options=XUAT_XU,
        index=0
    )

with col2:
    st.subheader("🔧 Thông số kỹ thuật")
    
    # Kiểu dáng
    kieu_dang = st.selectbox(
        "Kiểu dáng",
        options=sorted(KIEU_DANG),
        index=sorted(KIEU_DANG).index('Sedan')
    )
    
    # Hộp số
    hop_so = st.selectbox(
        "Hộp số",
        options=HOP_SO,
        index=0
    )
    
    # Nhiên liệu
    nhien_lieu = st.selectbox(
        "Nhiên liệu",
        options=NHIEN_LIEU,
        index=0
    )
    
    # Tỉnh thành
    city = st.selectbox(
        "Tỉnh/Thành phố",
        options=sorted(CITIES),
        index=sorted(CITIES).index('Hà Nội')
    )
    
    # Segment (tự động xác định dựa trên hãng)
    luxury_brands = ['mercedes-benz', 'bmw', 'audi', 'lexus', 'volvo', 
                     'land rover', 'porsche', 'volkswagen']
    segment = 'luxury' if category.lower() in luxury_brands else 'mass'
    
    st.info(f"Phân khúc: **{segment.upper()}**")

st.markdown("---")

# Nút dự đoán
if st.button("🔮 Dự đoán giá xe"):
    if model is None:
        st.error("Không thể dự đoán vì mô hình chưa được load!")
    else:
        # Tạo DataFrame với dữ liệu đầu vào
        input_data = pd.DataFrame({
            "Category": [category.lower()],
            "Xuất xứ": [xuat_xu],
            "Kiểu dáng": [kieu_dang],
            "Hộp số": [hop_so],
            "Nhiên liệu": [nhien_lieu],
            "Km": [float(km)],
            "City": [city],
            "Age": [float(age)],
            "Line": [line],
            "Segment": [segment]
        })
        
        try:
            # Dự đoán
            predicted_log_price = model.predict(input_data)
            predicted_price = np.expm1(predicted_log_price)[0]
            
            # Hiển thị kết quả
            st.markdown('<div class="result-box">', unsafe_allow_html=True)
            st.success("✅ Dự đoán thành công!")
            
            # Tạo 3 cột cho kết quả
            res_col1, res_col2, res_col3 = st.columns(3)
            
            with res_col1:
                st.metric(
                    label="💰 Giá dự đoán",
                    value=f"{predicted_price:,.0f} triệu VND"
                )
            
            with res_col2:
                price_billion = predicted_price / 1000
                st.metric(
                    label="💵 Tương đương",
                    value=f"{price_billion:.2f} tỷ VND"
                )
            
            with res_col3:
                price_range_low = predicted_price * 0.9
                price_range_high = predicted_price * 1.1
                st.metric(
                    label="📊 Khoảng giá ước tính",
                    value=f"{price_range_low:,.0f} - {price_range_high:,.0f}"
                )
            
            st.markdown('</div>', unsafe_allow_html=True)
            
            # Hiển thị thông tin chi tiết
            with st.expander("📝 Xem thông tin chi tiết đầu vào"):
                st.write("**Thông tin xe đã nhập:**")
                info_df = pd.DataFrame({
                    "Thuộc tính": ["Hãng xe", "Dòng xe", "Năm SX", "Tuổi xe", "Km đã đi", 
                                  "Xuất xứ", "Kiểu dáng", "Hộp số", "Nhiên liệu", 
                                  "Tỉnh/TP", "Phân khúc"],
                    "Giá trị": [category, line, nam_sx, f"{age} năm", f"{km:,} km",
                               xuat_xu, kieu_dang, hop_so, nhien_lieu, city, segment]
                })
                st.table(info_df)
                
        except Exception as e:
            st.error(f"❌ Lỗi khi dự đoán: {str(e)}")
            st.exception(e)

# Thông tin thêm
st.markdown("---")
with st.expander("ℹ️ Hướng dẫn sử dụng"):
    st.markdown("""
    ### Cách sử dụng:
    1. **Chọn hãng xe** từ danh sách dropdown
    2. **Nhập dòng xe** (ví dụ: Civic, Camry, CX-5...)
    3. **Chọn năm sản xuất** bằng thanh trượt
    4. **Nhập số km đã đi**
    5. **Chọn các thông số kỹ thuật**: Xuất xứ, Kiểu dáng, Hộp số, Nhiên liệu, Tỉnh/TP
    6. **Nhấn nút "Dự đoán giá xe"** để xem kết quả
    
    ### Lưu ý:
    - Mô hình được huấn luyện trên dữ liệu thực tế từ thị trường Việt Nam
    - Kết quả dự đoán là giá tham khảo, có thể dao động ±10%
    - Giá thực tế có thể thay đổi tùy theo tình trạng xe và điều kiện thị trường
    """)

# Footer
st.markdown("---")
st.markdown(
    "<p style='text-align: center; color: gray;'>© 2026 - Dự đoán giá xe ô tô | Powered by Streamlit & Machine Learning</p>",
    unsafe_allow_html=True
)
