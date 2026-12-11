# Tự động Phát hiện và Sửa lỗi Văn bản Tiếng Việt (VSEC + BARTpho)

Dự án xây dựng hệ thống tự động phát hiện và sửa lỗi chính tả / lỗi văn bản tiếng Việt trên bộ dữ liệu **VSEC** (`https://github.com/VSEC2021/VSEC`), sử dụng mô hình Sequence-to-Sequence **`vinai/bartpho-syllable`** kết hợp đối chiếu chuỗi để khoanh vùng vị trí lỗi và giao diện web tương tác bằng **Streamlit**.

---

## 1. Tính cấp thiết của đề tài

Tiếng Việt có hệ thống thanh điệu, dấu phụ và âm tiết phong phú, khiến lỗi gõ phím, sai dấu, nhầm âm tiết hoặc thiếu/thừa ký tự xảy ra phổ biến trong soạn thảo văn bản, bình luận mạng xã hội, nhập liệu hành chính và dữ liệu đầu vào cho các bài toán NLP downstream. Việc rà soát thủ công tốn nhiều thời gian và dễ bỏ sót, trong khi các quy tắc thay thế ký tự đơn thuần khó xử lý tốt ngữ cảnh câu. Do đó, xây dựng mô hình học sâu Seq2Seq chuyên biệt cho tiếng Việt giúp tự động hóa việc phát hiện và chuẩn hóa văn bản với độ chính xác cao và chi phí triển khai gọn nhẹ.

---

## 2. Mô hình sử dụng

* **Mô hình nền** `vinai/bartpho-syllable` — kiến trúc Encoder–Decoder (Seq2Seq) tiếng Việt được huấn luyện theo đơn vị âm tiết (`syllable`), phù hợp với đặc trưng tách âm tiết bằng khoảng trắng của tiếng Việt[cite: 6].
* **Cơ chế suy luận & phát hiện lỗi:**
  * Sinh văn bản đã sửa bằng **Beam Search** (`num_beams=5`, `max_length=128`) thông qua `AutoModelForSeq2SeqLM`[cite: 6, 7].
  * So sánh chuỗi âm tiết gốc và chuỗi âm tiết sau sửa bằng `difflib.SequenceMatcher` để trích xuất các đoạn thay đổi (`replace`, `delete`, `insert`), vị trí âm tiết `(i1, i2)`, cụm từ gốc (`wrong`) và gợi ý sửa (`suggestion`)[cite: 6, 7].

---

## 3. Dữ liệu, đặc trưng (Features) và Phương pháp từng phần

### 3.1. Dữ liệu và số lượng đặc trưng (Features) trong pipeline

Từ dữ liệu gốc `VSEC.jsonl`, script chuyển đổi xuất ra hai bảng dữ liệu mức câu và mức âm tiết[cite: 4]:

* **Dữ liệu mức câu (`vsec_sentences.csv`) — 6 cột/đặc trưng:**
  1. `sentence_id`: Chỉ số câu[cite: 4].
  2. `input_text`: Câu đầu vào ghép từ `current_syllable`[cite: 4].
  3. `target_text`: Câu đích sau khi áp dụng phương án sửa đầu tiên (`alternative_syllables[0]`) nếu âm tiết bị đánh dấu sai[cite: 4].
  4. `raw_text`: Văn bản gốc từ trường `text` của bản ghi JSONL[cite: 4].
  5. `error_count`: Tổng số âm tiết sai trong câu[cite: 4].
  6. `has_error`: Nhãn nhị phân (`1` nếu có ít nhất 1 lỗi, `0` nếu không có lỗi) — dùng để chia tầng (`stratify`) khi tách tập Train / Val / Test[cite: 4, 6].

* **Dữ liệu mức âm tiết (`vsec_tokens.csv`) — 6 cột/đặc trưng:**
  1. `sentence_id`: ID câu tương ứng[cite: 4].
  2. `token_id`: ID âm tiết theo annotation[cite: 4].
  3. `current_syllable`: Âm tiết hiện tại[cite: 4].
  4. `corrected_syllable`: Âm tiết đã sửa[cite: 4].
  5. `is_error`: Nhãn lỗi (`1` nếu sai, `0` nếu đúng)[cite: 4].
  6. `all_alternatives`: Danh sách các âm tiết gợi ý nối bằng dấu `|`[cite: 4].

* **Đặc trưng đầu vào cho mô hình Seq2Seq (`VSECSeq2SeqDataset`):** `input_ids`, `attention_mask` (độ dài tối đa `MAX_LEN = 128`, đệm/cắt về `max_length`) và `labels` (với `pad_token_id` được gán `-100` để bỏ qua khi tính loss)[cite: 6].

*(Lưu ý: Log huấn luyện không in tổng số câu toàn bộ dataset trước khi chia; tập Test được đánh giá gồm **935 câu**.)*

### 3.2. Phương pháp từng phần (Các module trong dự án)

* **Chuyển đổi dữ liệu VSEC (`convert_vsec.py`):** Đọc `VSEC.jsonl`, chuẩn hóa cặp câu `input_text` – `target_text` và xuất `vsec_sentences.csv` cùng `vsec_tokens.csv` (mã hóa `utf-8-sig`)[cite: 4].
* **Tiền xử lý văn bản (`preprocessing.py`):** Chuẩn hóa Unicode **NFC**, cắt khoảng trắng đầu/cuối, gộp nhiều khoảng trắng liên tiếp thành một khoảng trắng, loại bỏ dòng rỗng/thiếu cột `input_text` & `target_text` và khử trùng lặp[cite: 2].
* **Tạo lỗi tổng hợp (`generate_errors.py`):** Hàm `generate_error(text)` mô phỏng nhiễu ký tự chữ cái thông qua 3 phép biến đổi ngẫu nhiên: xóa ký tự (`delete`), hoán đổi hai ký tự liền kề (`swap`), hoặc thay thế bằng nguyên âm (`replace` trong `"aeiou"`)[cite: 1].
* **Kiểm tra phần cứng (`check_gpu.py`):** Kiểm tra phiên bản PyTorch, phiên bản CUDA, tình trạng `cuda.is_available()` và tên GPU khả dụng[cite: 5].
* **Huấn luyện & đánh giá Seq2Seq (`gpu_seq2seq_spell_checker.py`):**
  * Chia dữ liệu phân tầng theo `has_error` (80% train, 10% validation, 10% test từ `temp_df` 20%)[cite: 6].
  * Huấn luyện với `AdamW` (`lr=3e-5`, `weight_decay=0.01`), warmup tuyến tính (`warmup_ratio=0.08`), `BATCH_SIZE=8`, `GRAD_ACCUM=2` (effective batch size = 16), `MAX_LEN=128`, Mixed Precision `FP16` (`torch.amp.autocast` & `GradScaler`), gradient clipping (`max_norm=1.0`) và **Early Stopping** (`PATIENCE=3`)[cite: 6].
  * Lưu checkpoint tốt nhất theo `Val Loss` thấp nhất tại `./bartpho_vsec_best_model`[cite: 6].
* **Suy luận dòng lệnh (`interactive_spell_checker.py`):** Cung cấp lớp `GPUSpellChecker` hỗ trợ suy luận theo lô (`predict_batch`) và phát hiện/sửa từng câu (`detect_and_correct`) qua CLI[cite: 7].
* **Giao diện web (`app.py`):** Ứng dụng **Streamlit** cho phép nhập nhiều dòng văn bản, nhấn **Correct** và hiển thị kết quả sửa từng dòng (sử dụng `@st.cache_resource` để nạp mô hình một lần)[cite: 3].

---

## 4. Môi trường thực nghiệm

* **Hệ điều hành & môi trường Python:** Windows (`venv`), thư mục làm việc `E:\AISAMSUNG\VSEC\VSEC\Dataset`.
* **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU.
* **Chế độ tính toán:** AMP FP16 bật (`True`), `Peak VRAM = 8684 MB` trong quá trình huấn luyện.
* **Thư viện chính:** `torch`, `transformers`, `pandas`, `scikit-learn`, `tqdm`, `streamlit`.

---

## 5. Quá trình huấn luyện đạt đến mức nào

Quá trình huấn luyện cấu hình tối đa **7 epochs**, tuy nhiên mô hình **dừng sớm (Early Stopping) sau Epoch 6** vì `Val Loss` không cải thiện liên tiếp trong **3 epochs** (`Epoch 4`, `Epoch 5`, `Epoch 6`):

| Epoch | Train Loss | Val Loss | Learning Rate | Peak VRAM | Trạng thái checkpoint |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **1** | 0.4563 | 0.0758 | `2.80e-05` | 8684 MB | Lưu best model (`./bartpho_vsec_best_model`) |
| **2** | 0.0900 | 0.0643 | `2.33e-05` | 8684 MB | Lưu best model (`./bartpho_vsec_best_model`) |
| **3** | 0.0482 | **0.0551** | `1.87e-05` | 8684 MB | **Best Val Loss** — lưu tại `./bartpho_vsec_best_model` |
| **4** | 0.0277 | 0.0680 | `1.40e-05` | 8684 MB | Không cải thiện (1/3) |
| **5** | 0.0160 | 0.0683 | `9.37e-06` | 8684 MB | Không cải thiện (2/3) |
| **6** | 0.0100 | 0.0727 | `4.72e-06` | 8684 MB | Không cải thiện (3/3) → **Dừng sớm** |

* **Nhận xét:** `Train Loss` giảm đều từ `0.4563` xuống `0.0100`, trong khi `Val Loss` đạt đáy tốt nhất ở **Epoch 3 (`0.0551`)** rồi tăng nhẹ ở các epoch sau (dấu hiệu bắt đầu overfitting nhẹ trên tập train). Việc lưu theo `Val Loss` thấp nhất và dừng sớm giúp giữ được mô hình tổng quát hóa tốt nhất.

---

## 6. Kết quả đánh giá và Phát hiện lỗi (Detection)

Đánh giá trên **tập Test gồm 935 câu** với `num_beams = 5` sử dụng checkpoint tốt nhất (`Val Loss = 0.0551`):

### Kết quả sửa lỗi & mức ký tự
* **Sentence Exact Match:** **59.57%** (`557 / 935` câu khớp hoàn toàn 100% với `target_text`).
* **Character Error Rate (CER):** **0.97%** (tỷ lệ sai khác ký tự trên tổng số ký tự câu đích, càng thấp càng tốt).

### Kết quả phát hiện lỗi (Error Detection — mức câu: `input != pred` so với `input != target`)
* **Detection Precision:** **100.00%** (khi mô hình báo có thay đổi/lỗi so với câu gốc, tỷ lệ chính xác rất cao).
* **Detection Recall:** **87.81%** (phát hiện được 87.81% số câu thực sự có lỗi; còn ~12.19% câu có lỗi nhưng mô hình chưa sửa khác đi so với đầu vào).
* **Detection F1-score:** **93.51%**.

---

## 7. Hướng dẫn chạy nhanh

```bash
# 1. Kiểm tra GPU
python check_gpu.py

# 2. Chuyển đổi dữ liệu VSEC sang CSV (nếu chưa có)
python convert_vsec.py

# 3. Huấn luyện và đánh giá trên tập test
python gpu_seq2seq_spell_checker.py

# 4. Chạy thử trên terminal
python interactive_spell_checker.py

# 5. Khởi chạy giao diện web Streamlit
streamlit run app.py