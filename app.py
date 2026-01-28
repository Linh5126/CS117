import streamlit as st
import tensorflow as tf
import pickle
import numpy as np
import os
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ==========================================
# 1. CẤU HÌNH & HÀM HỖ TRỢ
# ==========================================
st.set_page_config(
    page_title="Sarcasm Detector",
    page_icon="😏",
    layout="centered"
)

# Các hằng số phải khớp với lúc train
MAX_SEQ_LEN = 50
MODEL_PATH = 'sarcasm_dual_stream.keras'
TOKENIZER_PATH = 'tokenizer.pickle'
EMOJI_VECT_PATH = 'emoji_vectorizer.pickle'

# Hàm tách Emoji (Logic cũ)
def extract_emojis(text):
    return ''.join(c for c in text if ord(c) > 0x1F000)

# Hàm làm sạch Text (Logic cũ)
def clean_text(text):
    return ''.join(c for c in text if ord(c) <= 0x1F000)

# ==========================================
# 2. LOAD RESOURCES (CACHED)
# ==========================================
@st.cache_resource
def load_all_resources():
    """Load model và các bộ xử lý 1 lần duy nhất để tối ưu tốc độ"""
    try:
        # Load Model
        model = tf.keras.models.load_model(MODEL_PATH)
        
        # Load Tokenizer
        with open(TOKENIZER_PATH, 'rb') as handle:
            tokenizer = pickle.load(handle)
            
        # Load Emoji Vectorizer
        with open(EMOJI_VECT_PATH, 'rb') as handle:
            emoji_vect = pickle.load(handle)
            
        return model, tokenizer, emoji_vect
    except Exception as e:
        st.error(f"Lỗi khi load file: {e}")
        st.stop()

# Gọi hàm load
model, tokenizer, emoji_vect = load_all_resources()

# ==========================================
# 3. GIAO DIỆN NGƯỜI DÙNG (UI)
# ==========================================
st.title("😏 Decoding The Hidden Smile")
st.markdown("**Dual-Stream Bi-LSTM Network Demo**")
st.markdown("---")

# Input text
input_text = st.text_area("Nhập câu bình luận (có kèm emoji):", height=100, 
                          placeholder="Ví dụ: Mày thông minh quá cơ 🙂")

if st.button("Phân tích cảm xúc", type="primary"):
    if not input_text.strip():
        st.warning("Vui lòng nhập nội dung!")
    else:
        with st.spinner('Đang phân tích...'):
            # --- XỬ LÝ DỮ LIỆU ---
            # 1. Tách luồng (Decomposition)
            txt_clean = clean_text(input_text)
            emojis_found = extract_emojis(input_text)
            
            # 2. Vector hóa Text
            seq = tokenizer.texts_to_sequences([txt_clean])
            pad = pad_sequences(seq, maxlen=MAX_SEQ_LEN, padding='post', truncating='post')
            
            # 3. Vector hóa Emoji
            # Lưu ý: Nếu không có emoji, vect vẫn sẽ tạo vector 0 đúng kích thước
            emo_vec = emoji_vect.transform([emojis_found]).toarray()
            
            # --- DỰ ĐOÁN ---
            # Model nhận list gồm [input_text, input_emoji]
            prediction_prob = model.predict([pad, emo_vec])[0][0]
            
            # Ngưỡng (Threshold)
            is_sarcastic = prediction_prob > 0.5
            
            # --- HIỂN THỊ KẾT QUẢ ---
            st.markdown("### Kết quả phân tích:")
            
            col1, col2 = st.columns([1, 2])
            
            with col1:
                if is_sarcastic:
                    st.error("### 🚨 SARCASM")
                    st.image("https://media.giphy.com/media/l3q2K5jinAlChoCLS/giphy.gif", width=150)
                else:
                    st.success("### ✅ NORMAL")
                    st.image("https://media.giphy.com/media/111ebonMs90YLu/giphy.gif", width=150)
            
            with col2:
                st.metric("Độ châm biếm (Probability)", f"{prediction_prob*100:.2f}%")
                
                # Thanh tiến trình
                st.progress(float(prediction_prob))
                
                st.write("---")
                st.markdown("#### 🔍 Phân tích chi tiết (Model View):")
                st.text(f"📝 Text Stream: '{txt_clean.strip()}'")
                if emojis_found:
                    st.text(f"😊 Emoji Stream: '{emojis_found}'")
                else:
                    st.text("😊 Emoji Stream: (Không tìm thấy emoji)")

# Footer
st.markdown("---")
st.caption("Developed with TensorFlow & Streamlit")