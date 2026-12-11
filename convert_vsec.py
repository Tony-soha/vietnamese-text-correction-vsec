import json
import pandas as pd

INPUT_FILE = "VSEC.jsonl"
SENTENCE_CSV = "vsec_sentences.csv"
TOKEN_CSV = "vsec_tokens.csv"

sentence_rows = []
token_rows = []

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    for sent_idx, line in enumerate(f):
        line = line.strip()
        if not line:
            continue
        record = json.loads(line)
        annotations = record.get("annotations", [])

        src_syllables = []
        tgt_syllables = []
        error_count = 0

        for ann in annotations:
            cur = ann["current_syllable"]
            is_correct = ann["is_correct"]
            alts = ann.get("alternative_syllables", [])

            # Lấy từ sửa đầu tiên nếu âm tiết bị sai và có gợi ý
            corrected = alts[0] if (not is_correct and len(alts) > 0) else cur

            src_syllables.append(cur)
            tgt_syllables.append(corrected)
            if not is_correct:
                error_count += 1

            # Dữ liệu mức âm tiết (cho bài toán phát hiện lỗi / gán nhãn chuỗi)
            token_rows.append({
                "sentence_id": sent_idx,
                "token_id": ann["id"],
                "current_syllable": cur,
                "corrected_syllable": corrected,
                "is_error": 0 if is_correct else 1,
                "all_alternatives": "|".join(alts)
            })

        # Dữ liệu mức câu (cho bài toán Seq2Seq: ViT5, BARTpho, T5, LSTM...)
        sentence_rows.append({
            "sentence_id": sent_idx,
            "input_text": " ".join(src_syllables),
            "target_text": " ".join(tgt_syllables),
            "raw_text": record.get("text", ""),
            "error_count": error_count,
            "has_error": 1 if error_count > 0 else 0
        })

# Xuất ra 2 file CSV chuẩn UTF-8 BOM (mở được trực tiếp bằng Excel mà không lỗi font tiếng Việt)
df_sentences = pd.DataFrame(sentence_rows)
df_tokens = pd.DataFrame(token_rows)

df_sentences.to_csv(SENTENCE_CSV, index=False, encoding="utf-8-sig")
df_tokens.to_csv(TOKEN_CSV, index=False, encoding="utf-8-sig")

print(f"Đã xuất {len(df_sentences)} câu -> {SENTENCE_CSV}")
print(f"Đã xuất {len(df_tokens)} âm tiết -> {TOKEN_CSV}")