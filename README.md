# 😏 Sarcasm Detection in Vietnamese Comments with Emojis

> **Decoding The Hidden Smile**  
> Đồ án xây dựng mô hình phát hiện câu châm biếm/mỉa mai trong bình luận tiếng Việt, đặc biệt tập trung vào trường hợp câu có sử dụng **emoji** và ngôn ngữ informal của mạng xã hội.

---

## 📌 Giới thiệu

Trong giao tiếp trên mạng xã hội, một câu bình luận tiếng Việt có thể mang nghĩa hoàn toàn khác với nghĩa bề mặt. Ví dụ, một câu nghe có vẻ tích cực nhưng đi kèm emoji hoặc ngữ cảnh phù hợp có thể biểu thị sự mỉa mai, châm biếm hoặc trêu đùa.

Đồ án này hướng đến bài toán **Sarcasm Detection** cho bình luận tiếng Việt, với đầu vào gồm:

```text
Raw Comment = Text + Emojis
```

và đầu ra là nhãn nhị phân:

| Nhãn | Ý nghĩa |
|---|---|
| `0` | Không châm biếm / bình thường |
| `1` | Châm biếm / mỉa mai |

Mục tiêu chính của đồ án là kiểm chứng giả thuyết:

> Emoji không chỉ là ký hiệu cảm xúc trang trí, mà có thể là tín hiệu quan trọng giúp phát hiện sự “lệch nghĩa” giữa nội dung văn bản và sắc thái biểu cảm.

---

## 🎯 Mục tiêu đồ án

- Xây dựng mô hình phân loại bình luận tiếng Việt thành **Sarcastic** hoặc **Non-Sarcastic**.
- Tách riêng hai nguồn thông tin:
  - **Text Stream**: phần văn bản của bình luận.
  - **Emoji Stream**: phần emoji xuất hiện trong bình luận.
- Kết hợp hai luồng đặc trưng bằng kiến trúc **Dual-Stream Fusion**.
- Xây dựng demo giao diện người dùng bằng **Streamlit**.
- Đánh giá mô hình bằng các chỉ số: Precision, Recall, F1-score và Accuracy.

---

## 🧠 Ý tưởng chính

Các mô hình phân tích cảm xúc truyền thống thường xử lý văn bản và emoji như những tín hiệu độc lập. Tuy nhiên, trong châm biếm, ý nghĩa thường xuất hiện từ sự **mâu thuẫn** giữa nội dung câu và biểu cảm đi kèm.

Ví dụ:

```text
"Mày thông minh quá cơ 🙂"
```

Câu này có vẻ tích cực về mặt từ ngữ, nhưng trong ngữ cảnh giao tiếp mạng xã hội, emoji và cách diễn đạt có thể biểu thị ý mỉa mai.

Vì vậy, đồ án sử dụng hướng tiếp cận **Dual-Stream**:

```text
Input Comment
     │
     ├── Text Stream  ──> Tokenizer + Padding ──> Embedding + Bi-LSTM
     │
     └── Emoji Stream ──> CountVectorizer ─────> Dense Layer
                                      │
                                      ▼
                             Feature Fusion
                                      │
                                      ▼
                         Binary Classification
```

---

## 🏗️ Kiến trúc mô hình

Mô hình hiện tại là một phiên bản **pilot baseline**, sử dụng kiến trúc:

- **Text Branch**
  - Tokenizer
  - Padding với độ dài tối đa `50`
  - Embedding Layer
  - Bidirectional LSTM
  - Dropout

- **Emoji Branch**
  - Tách emoji khỏi câu gốc
  - Vector hóa emoji bằng `CountVectorizer`
  - Dense Layer để học biểu diễn emoji

- **Fusion Layer**
  - Nối đặc trưng từ hai nhánh
  - Dense Layer
  - Output Layer với hàm kích hoạt `sigmoid`

Thông số chính trong code:

| Thành phần | Giá trị |
|---|---|
| `MAX_VOCAB_SIZE` | `5000` |
| `MAX_SEQ_LEN` | `50` |
| Text Embedding Dimension | `64` |
| Bi-LSTM Units | `32` |
| Emoji Dense Units | `16` |
| Output Activation | `sigmoid` |
| Loss Function | `binary_crossentropy` |
| Optimizer | `Adam(learning_rate=0.001)` |
| Epochs | `10` |
| Batch size | `16` |

---

## 📁 Cấu trúc thư mục

```text
CS117-main/
│
├── CS117.ipynb                      # Notebook huấn luyện và đánh giá mô hình
├── CS117.pdf                        # Poster / tài liệu mô tả ý tưởng đồ án
├── app.py                           # Ứng dụng demo bằng Streamlit
│
├── sarcasm_dual_stream.keras        # Mô hình đã huấn luyện
├── tokenizer.pickle                 # Tokenizer cho Text Stream
├── emoji_vectorizer.pickle          # Bộ vector hóa Emoji Stream
│
├── train_sarcasm_labeled.xlsx       # Tập train đã gán nhãn sarcasm
├── valid_sarcasm_labeled.xlsx       # Tập validation đã gán nhãn sarcasm
├── test_sarcasm_labeled.xlsx        # Tập test đã gán nhãn sarcasm
│
├── train_nor_811.xlsx               # Dữ liệu tiếng Việt gốc / dữ liệu cảm xúc
├── valid_nor_811.xlsx               # Dữ liệu validation gốc
└── test_nor_811.xlsx                # Dữ liệu test gốc
```

---

## 📊 Dữ liệu

Pipeline huấn luyện hiện tại sử dụng các file đã gán nhãn sarcasm:

| File | Số dòng | Vai trò |
|---|---:|---|
| `train_sarcasm_labeled.xlsx` | 511 | Huấn luyện |
| `valid_sarcasm_labeled.xlsx` | 72 | Validation |
| `test_sarcasm_labeled.xlsx` | 79 | Kiểm thử |

Trong notebook, tập `valid_sarcasm_labeled.xlsx` và `test_sarcasm_labeled.xlsx` được gộp lại thành tập đánh giá cuối cùng:

```text
Final test set = validation set + test set = 151 samples
```

Phân bố nhãn trong tập train:

| Nhãn | Số lượng |
|---|---:|
| Non-Sarcastic (`0`) | 400 |
| Sarcastic (`1`) | 111 |

Phân bố này cho thấy dữ liệu bị **mất cân bằng lớp**, trong đó lớp `Non-Sarcastic` chiếm đa số. Vì vậy, notebook có sử dụng `class_weight` để giảm ảnh hưởng của mất cân bằng dữ liệu khi huấn luyện.

---

## 🔄 Pipeline xử lý

Quy trình chính của đồ án gồm các bước:

### 1. Load dữ liệu

Notebook sử dụng hàm `smart_load()` để đọc linh hoạt cả file `.xlsx` và `.csv`.

```python
train_df = find_and_load(possible_train_files)
valid_df = find_and_load(possible_valid_files)
test_df_part = find_and_load(possible_test_files)
```

### 2. Tách văn bản và emoji

Mỗi bình luận được tách thành hai phần:

- `text_clean`: phần văn bản sau khi loại emoji.
- `emoji_extract`: chuỗi emoji được trích xuất từ câu.

```python
def extract_emojis(text):
    return ''.join(c for c in text if ord(c) > 0x1F000)

def clean_text(text):
    return ''.join(c for c in text if ord(c) <= 0x1F000)
```

### 3. Vector hóa Text Stream

- Dùng `Tokenizer` của Keras.
- Giới hạn từ vựng tối đa 5000 từ.
- Padding câu về độ dài 50 token.

### 4. Vector hóa Emoji Stream

- Dùng `CountVectorizer` với `analyzer='char'`.
- Mỗi emoji được xem như một ký tự/tín hiệu riêng.
- Kết quả là vector đặc trưng emoji cho từng câu.

### 5. Huấn luyện mô hình Dual-Stream Bi-LSTM

Mô hình nhận hai input:

```python
model.predict([text_input, emoji_input])
```

Trong đó:

- `text_input`: chuỗi token đã padding.
- `emoji_input`: vector emoji.

### 6. Đánh giá và demo

Sau khi huấn luyện, mô hình được đánh giá bằng `classification_report`, sau đó triển khai demo với Streamlit.

---

## 📈 Kết quả thực nghiệm

Kết quả pilot trên tập đánh giá gồm 151 mẫu:

| Lớp | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Non-Sarcastic | 0.78 | 0.83 | 0.81 | 113 |
| Sarcastic | 0.39 | 0.32 | 0.35 | 38 |
| **Accuracy** |  |  | **0.70** | 151 |
| **Macro Avg** | 0.59 | 0.57 | 0.58 | 151 |
| **Weighted Avg** | 0.68 | 0.70 | 0.69 | 151 |

### Nhận xét

- Mô hình nhận diện lớp **Non-Sarcastic** tương đối tốt.
- Lớp **Sarcastic** còn khó nhận diện do:
  - số lượng dữ liệu sarcasm ít;
  - dữ liệu bị mất cân bằng;
  - sarcasm phụ thuộc mạnh vào ngữ cảnh;
  - nhiều câu châm biếm ngầm không thể suy ra chỉ từ text + emoji.
- Đây là kết quả ở giai đoạn **pilot**, mục tiêu chính là kiểm chứng luồng xử lý và kiến trúc Dual-Stream, chưa nhằm đạt SOTA.

---

## 🖥️ Demo Streamlit

File `app.py` cung cấp giao diện demo đơn giản:

- Nhập bình luận tiếng Việt có thể kèm emoji.
- Tách bình luận thành Text Stream và Emoji Stream.
- Dự đoán xác suất châm biếm.
- Hiển thị kết quả:
  - `SARCASM`
  - `NORMAL`
- Hiển thị probability và phần phân tích tách luồng.

Giao diện demo sử dụng:

```python
streamlit
tensorflow
pickle
numpy
```

---

## ⚙️ Cài đặt môi trường

Khuyến nghị sử dụng Python 3.10 hoặc 3.11.

### 1. Clone project

```bash
git clone <your-repository-url>
cd CS117-main
```

### 2. Tạo môi trường ảo

Trên Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

Trên macOS/Linux:

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Cài đặt thư viện

```bash
pip install pandas numpy scikit-learn tensorflow streamlit openpyxl
```

Nếu chạy notebook, cài thêm Jupyter:

```bash
pip install notebook
```

---

## 🚀 Cách chạy project

### Cách 1: Chạy demo Streamlit

Đảm bảo các file sau nằm cùng thư mục với `app.py`:

```text
app.py
sarcasm_dual_stream.keras
tokenizer.pickle
emoji_vectorizer.pickle
```

Sau đó chạy:

```bash
streamlit run app.py
```

Trình duyệt sẽ mở giao diện demo. Nếu không tự mở, truy cập đường dẫn được Streamlit in ra trong terminal, thường là:

```text
http://localhost:8501
```

### Cách 2: Huấn luyện lại mô hình bằng notebook

Mở notebook:

```bash
jupyter notebook CS117.ipynb
```

Sau đó chạy các cell theo thứ tự.

Để notebook chạy đúng, cần đặt các file dữ liệu sau trong cùng thư mục:

```text
train_sarcasm_labeled.xlsx
valid_sarcasm_labeled.xlsx
test_sarcasm_labeled.xlsx
```

---

## 🧪 Ví dụ sử dụng demo

Input:

```text
Mày thông minh quá cơ 🙂
```

Output mong đợi:

```text
SARCASM / NORMAL
Probability: giá trị xác suất mô hình dự đoán
```

Demo cũng hiển thị:

```text
Text Stream: phần văn bản sau khi bỏ emoji
Emoji Stream: các emoji được tách ra từ câu
```

---

## 🧩 Các file mô hình đã lưu

| File | Vai trò |
|---|---|
| `sarcasm_dual_stream.keras` | Mô hình Dual-Stream Bi-LSTM đã huấn luyện |
| `tokenizer.pickle` | Tokenizer dùng để biến đổi văn bản thành chuỗi chỉ số |
| `emoji_vectorizer.pickle` | CountVectorizer dùng để vector hóa emoji |

> Lưu ý: Khi chạy demo, ba file trên phải khớp với nhau vì chúng được tạo ra từ cùng một quá trình huấn luyện.

---

## ⚠️ Lưu ý khi chạy

### 1. Không load được model

Kiểm tra file:

```text
sarcasm_dual_stream.keras
```

có nằm cùng thư mục với `app.py` hay không.

### 2. Không load được tokenizer hoặc emoji vectorizer

Kiểm tra hai file:

```text
tokenizer.pickle
emoji_vectorizer.pickle
```

có nằm cùng thư mục với `app.py` hay không.

### 3. Lỗi khi đọc file Excel

Cài thêm `openpyxl`:

```bash
pip install openpyxl
```

### 4. Kết quả dự đoán chưa ổn định

Đây là mô hình pilot với tập dữ liệu nhỏ và mất cân bằng. Với các câu sarcasm ngầm, câu thiếu ngữ cảnh hoặc slang mới, mô hình có thể dự đoán sai.

---

## 📌 Hạn chế hiện tại

- Tập dữ liệu sarcasm còn nhỏ.
- Dữ liệu bị mất cân bằng giữa hai lớp.
- Mô hình chưa sử dụng pre-trained language model như PhoBERT.
- Chưa khai thác đầy đủ ngữ cảnh hội thoại.
- Emoji mới, slang Gen Z hoặc cách dùng emoji theo trend có thể chưa xuất hiện trong dữ liệu huấn luyện.
- Mô hình hiện tại là baseline LSTM, chưa phải kiến trúc Transformer hoàn chỉnh.

---

## 🔮 Hướng phát triển

Một số hướng có thể cải thiện đồ án:

- Mở rộng tập dữ liệu bằng cách thu thập thêm bình luận Facebook/TikTok.
- Gán nhãn dữ liệu theo nhiều người đánh giá để giảm chủ quan.
- Sử dụng **PhoBERT** hoặc các mô hình tiếng Việt pre-trained.
- Thay Bi-LSTM bằng Transformer Encoder.
- Xây dựng Emoji Embedding thay vì chỉ dùng CountVectorizer.
- Thử kiến trúc Cross-Attention giữa text và emoji để phát hiện xung đột ngữ nghĩa.
- Bổ sung ngữ cảnh hội thoại trước/sau bình luận.
- Cải thiện giao diện demo với lịch sử dự đoán, biểu đồ xác suất và ví dụ mẫu.
- Đánh giá thêm bằng confusion matrix, ROC-AUC và error analysis.

---

## 👥 Thành viên thực hiện

| Họ tên | MSSV |
|---|---|
| Lê Xuân Song Lĩnh | 23520845 |
| Trần Khoa Tuấn | 22521611 |

---

## 🛠️ Công nghệ sử dụng

- Python
- TensorFlow / Keras
- Scikit-learn
- Pandas
- NumPy
- Streamlit
- Jupyter Notebook

---

## 📚 Tài liệu trong project

- `CS117.ipynb`: Notebook chính để huấn luyện và đánh giá mô hình.
- `CS117.pdf`: Poster/tài liệu mô tả bài toán, kiến trúc đề xuất, kết quả và hướng phát triển.
- `app.py`: Demo triển khai mô hình đã huấn luyện.

---

## ✅ Kết luận

Đồ án đã xây dựng được một hệ thống pilot cho bài toán phát hiện châm biếm trong bình luận tiếng Việt có emoji. Kết quả cho thấy hướng tiếp cận **Dual-Stream Text + Emoji** có tiềm năng, nhưng hiệu quả nhận diện lớp sarcasm vẫn bị giới hạn bởi kích thước và chất lượng dữ liệu.

Điểm quan trọng của đồ án không chỉ nằm ở độ chính xác hiện tại, mà ở việc chứng minh rằng sarcasm trong tiếng Việt cần được xử lý như một bài toán **ngữ nghĩa + văn hóa + tín hiệu biểu cảm**, thay vì chỉ là phân loại cảm xúc thông thường.
