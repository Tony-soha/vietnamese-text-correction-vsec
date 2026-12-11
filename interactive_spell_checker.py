import difflib
import os
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

MODEL_DIR = "./bartpho_vsec_best_model"
MAX_LEN = 128

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"


class GPUSpellChecker:
    def __init__(self, model_dir: str = MODEL_DIR):
        if not os.path.exists(os.path.join(model_dir, "config.json")):
            raise FileNotFoundError(
                f"Không tìm thấy mô hình tại '{model_dir}'. Hãy hoàn tất huấn luyện trước."
            )
        self.device = DEVICE
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=False)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_dir).to(self.device)
        self.model.eval()

    def predict_batch(self, sentences, batch_size: int = 16, num_beams: int = 5):
        preds = []
        for i in range(0, len(sentences), batch_size):
            chunk = [str(s) for s in sentences[i : i + batch_size]]
            enc = self.tokenizer(
                chunk,
                padding=True,
                truncation=True,
                max_length=MAX_LEN,
                return_tensors="pt",
            ).to(self.device)

            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=USE_AMP):
                    gen_ids = self.model.generate(
                        input_ids=enc["input_ids"],
                        attention_mask=enc["attention_mask"],
                        max_length=MAX_LEN,
                        num_beams=num_beams,
                        early_stopping=True,
                    )

            decoded = self.tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
            preds.extend([d.strip() for d in decoded])
        return preds

    def detect_and_correct(self, sentence: str, num_beams: int = 5):
        corrected_sentence = self.predict_batch([sentence], batch_size=1, num_beams=num_beams)[0]
        orig_tokens = sentence.split()
        corr_tokens = corrected_sentence.split()
        matcher = difflib.SequenceMatcher(None, orig_tokens, corr_tokens)

        detected_errors = []
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag != "equal":
                detected_errors.append({
                    "type": tag,
                    "position": (i1, i2),
                    "wrong": " ".join(orig_tokens[i1:i2]),
                    "suggestion": " ".join(corr_tokens[j1:j2]),
                })

        return {
            "original": sentence,
            "corrected": corrected_sentence,
            "has_error": len(detected_errors) > 0,
            "errors": detected_errors,
        }


if __name__ == "__main__":
    checker = GPUSpellChecker(MODEL_DIR)
    print(f"Đang chạy trên thiết bị: {DEVICE} | Sẵn sàng sửa chính tả (gõ 'exit' để thoát):")
    while True:
        line = input("\nNhập văn bản: ").strip()
        if not line or line.lower() == "exit":
            break
        res = checker.detect_and_correct(line, num_beams=5)
        print("-> Đã sửa   :", res["corrected"])
        if res["has_error"]:
            print("-> Chi tiết :", res["errors"])
        else:
            print("-> Không phát hiện lỗi.")