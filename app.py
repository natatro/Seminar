import streamlit as st
from transformers import pipeline
from underthesea import word_tokenize
import unicodedata
import re
import pandas as pd
# Import các hàm từ database.py đã được cung cấp
from database import init_database, save_to_database, get_history, get_total_count, delete_all_history, get_history_paginated

# Khởi tạo database và session state (đảm bảo môi trường chạy)
init_database()

if 'page_offset' not in st.session_state:
    st.session_state.page_offset = 0

# 1. Tải Model (pipeline) - Dùng st.cache_resource để chỉ tải một lần
@st.cache_resource
def load_model():
    model_name = "wonrax/phobert-base-vietnamese-sentiment"
    model_pipeline = pipeline(
        "sentiment-analysis",
        model=model_name,
        tokenizer=model_name
    )
    return model_pipeline

classifier = load_model()

# Từ điển sửa lỗi không dấu và viết tắt - Sử dụng regex để thay thế từ hoàn chỉnh
NO_DIACRITICS_DICT = {
    r'\bcam on\b': 'cảm ơn',
    r'\br[aâ]t\b': 'rất',
    r'\btoi\b': 'tồi',
    r'\bkhong\b': 'không',
    r'\bko\b': 'không',
    r'\bduoc\b': 'được',
    r'\bdc\b': 'được',
    r'\bđc\b': 'được',
    r'\bminh\b': 'mình',
    r'\bban\b': 'bạn',
    r'\bsp\b': 'sản phẩm',
    r'\bdep\b': 'đẹp',
    r'\btot\b': 'tốt',
    r'\bthanks\b': 'cảm ơn',
    r'\bthank\b': 'cảm ơn',
    r'\bok\b': 'tốt',
    r'\bshop\b': 'cửa hàng',
    r'\bs[hi]p\b': 'giao hàng',
    r'\bdo\b': 'dở',
    r'\bk\b': 'không',
    r'\bkh\b': 'không',
    r'\bvs\b': 'với',
    r'\bms\b': 'mới',
    r'\bmn\b': 'mọi người',
    r'\bmk\b': 'mình',
    r'\bmik\b': 'mình',
    r'\bthx\b': 'cảm ơn',
    r'\btc\b': 'tạm biệt',
    r'\bbye\b': 'tạm biệt',
    r'\bokela\b': 'tốt',
    r'\blm\b': 'làm',
    r'\blmđ\b': 'làm được',
    r'\bko dc\b': 'không được',
    r'\bhaiz\b': 'buồn',
    r'\bzzz\b': 'chán',
}

# HÀM: Chuẩn hóa văn bản
def normalize_text(text):
    try:
        text = text.lower() # 1. Chuyển thành chữ thường
        
        # 2. Áp dụng từ điển sửa lỗi không dấu/viết tắt
        for pattern, replacement in NO_DIACRITICS_DICT.items():
            text = re.sub(pattern, replacement, text)
        
        text = unicodedata.normalize('NFC', text) # 3. Chuẩn hóa Unicode
        text = text.strip() # 4. Xóa khoảng trắng đầu/cuối
        text = re.sub(r'\s+', ' ', text) # 5. Chuẩn hóa khoảng trắng dư thừa
        return text
    except Exception as e:
        print(f"Lỗi khi chuẩn hóa văn bản: {e}")
        return text

# Cấu hình trang (Page Configuration)
st.set_page_config(
    page_title="Phân tích Cảm xúc Tiếng Việt",
    page_icon="💬",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# HEADER SECTION
with st.container():
    st.title("💬 Ứng dụng Phân tích Cảm xúc Tiếng Việt")
    st.markdown("""
        Chào mừng bạn đến với công cụ phân tích cảm xúc mạnh mẽ!
        Hãy nhập một câu hoặc đoạn văn bản tiếng Việt bất kỳ vào ô bên dưới để khám phá xem nó mang sắc thái tích cực, tiêu cực hay trung tính.
    """)
    st.divider()

# INPUT SECTION
with st.container():
    st.subheader("Nhập văn bản của bạn:")
    user_input = st.text_area(
        "Vui lòng nhập văn bản tiếng Việt vào đây 👇",
        height=150,
        key="user_text_area"
    )

    col1, col2 = st.columns([0.2, 0.8])
    with col1:
        analyze_button = st.button("Phân tích")
    with col2:
        if not user_input and analyze_button:
            st.warning("Vui lòng nhập văn bản để phân tích.", icon="⚠️")

# RESULT SECTION
if analyze_button and user_input:
    with st.container():
        st.divider()
        st.subheader("✨ Kết quả Phân tích:")

        with st.spinner('Đang phân tích cảm xúc...'):
            # QUY TRÌNH TIỀN XỬ LÝ CHO PHO-BERT
            normalized_input = normalize_text(user_input)
            tokenized_list = word_tokenize(normalized_input)
            # Thay thế khoảng trắng bằng dấu gạch dưới theo yêu cầu của PhoBERT
            processed_tokens = [token.replace(' ', '_') for token in tokenized_list]
            processed_text = ' '.join(processed_tokens)

            # Gọi mô hình
            result = classifier(processed_text)

            label = result[0]['label']
            score = result[0]['score']

            # Ghi đè nhãn thành 'NEU' nếu điểm tin cậy < 0.5 (Quy tắc độ tin cậy thấp)
            if score < 0.5:
                label = 'NEU'

            # Lưu vào database
            save_to_database(user_input, normalized_input, label, score)

            col_label, col_score = st.columns(2)
            with col_label:
                st.metric(label="Sắc thái chính", value=label)
            with col_score:
                st.metric(label="Độ tin cậy", value=f"{score*100:.2f}%")

            st.markdown("---")

            if label == 'POS':
                st.success("🎉 Đây là một bình luận **tích cực**! Nội dung thể hiện sự hài lòng hoặc quan điểm tốt đẹp.")
                st.balloons()
            elif label == 'NEG':
                st.error("💔 Đây là một bình luận **tiêu cực**! Nội dung có thể thể hiện sự không hài lòng hoặc phê phán.")
                st.snow()
            else:
                st.info("💡 Đây là một bình luận **trung tính**. Nội dung có vẻ khách quan hoặc không rõ ràng về cảm xúc.")
            # Hiển thị thêm chi tiết xử lý
            with st.expander("Xem chi tiết quá trình xử lý"):
                st.write(f"**Văn bản gốc:** `{user_input}`")
                st.write(f"**Văn bản đã chuẩn hóa (và sửa lỗi):** `{normalized_input}`")
                st.write(f"**Văn bản đã token hóa & xử lý cho mô hình:** `{processed_text}`")
                st.write(f"**Kết quả thô từ mô hình:** `{result}`")


# TAB: LỊCH SỬ PHÂN TÍCH
st.markdown("---")
st.subheader("📊 Lịch sử phân tích")

tab1, tab2 = st.tabs(["Tất cả", "Thống kê"])

with tab1:
    total_records = get_total_count()

    if total_records > 0:
        # Giới hạn hiển thị ban đầu là 50 + số lượng đã tải thêm
        limit_to_show = 50 + st.session_state.page_offset

        if limit_to_show > total_records:
            limit_to_show = total_records

        # Lấy dữ liệu với giới hạn hiện tại
        history_df = get_history_paginated(offset=0, limit=limit_to_show)

        if history_df is not None and len(history_df) > 0:
            st.dataframe(
                history_df[['input_text', 'sentiment_label', 'timestamp']],
                # Đã thay thế use_container_width=True bằng width='stretch' để khắc phục lỗi thời
                width='stretch', 
                column_config={
                    'input_text': 'Câu nhập vào',
                    'sentiment_label': 'Cảm xúc',
                    'timestamp': 'Thời gian'
                }
            )

            col_down, col_load, col_delete = st.columns(3)

            with col_down:
                csv = history_df.to_csv(index=False, encoding='utf-8-sig')
                st.download_button(
                    label="📥 Tải xuống CSV",
                    data=csv,
                    file_name="sentiment_analysis_history.csv",
                    mime="text/csv"
                )

            with col_load:
                # Nút tải thêm chỉ hiển thị nếu còn dữ liệu để tải
                if limit_to_show < total_records:
                    if st.button("📥 Tải thêm (+10)"):
                        st.session_state.page_offset += 10
                        st.rerun()
                else:
                    st.caption("Đã hiển thị toàn bộ dữ liệu")

            with col_delete:
                # Nút xóa lịch sử
                if st.button("🗑️ Xóa toàn bộ lịch sử"):
                    if delete_all_history():
                        st.success("Đã xóa toàn bộ lịch sử phân tích!")
                        st.session_state.page_offset = 0
                        st.rerun()
                    else:
                        st.error("Lỗi khi xóa lịch sử")
        else:
            st.info("Chưa có lịch sử phân tích nào.")

with tab2:
    history_df = get_history()
    if history_df is not None and len(history_df) > 0:
        # Tính toán thống kê
        total = len(history_df)
        pos_count = len(history_df[history_df['sentiment_label'] == 'POS'])
        neg_count = len(history_df[history_df['sentiment_label'] == 'NEG'])
        neu_count = len(history_df[history_df['sentiment_label'] == 'NEU'])
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Tổng số", total)
        with col2:
            st.metric("Tích cực 🎉", pos_count)
        with col3:
            st.metric("Tiêu cực 💔", neg_count)
        with col4:
            st.metric("Trung tính 💡", neu_count)
        
        # Biểu đồ cột thống kê
        st.bar_chart({
            'Tích cực': [pos_count],
            'Tiêu cực': [neg_count],
            'Trung tính': [neu_count]
        })

    else:
        st.info("Chưa có dữ liệu để thống kê.")
        
# FOOTER
st.markdown("---")
st.caption("Ứng dụng được phát triển với Streamlit và PhoBERT.")