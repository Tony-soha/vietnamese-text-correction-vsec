import difflib
import json
import os
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)


# ==========================================
# 1. CẤU HÌNH TỐI ƯU ĐỘ CHÍNH XÁC (RTX 3050 4GB)
# ==========================================
MODEL_NAME = "vinai/bartpho-syllable"
MAX_LEN = 128
BATCH_SIZE = 8
GRAD_ACCUM = 2      # Effective batch size = 8 * 2 = 16
EPOCHS = 7          # Tăng để học sâu hơn; luôn lưu mốc Val Loss tốt nhất
LR = 3e-5           # Nhẹ hơn 5e-5 để fine-tune BARTpho ổn định
WARMUP_RATIO = 0.08
WEIGHT_DECAY = 0.01
PATIENCE = 3        # Dừng sớm nếu Val Loss không cải thiện sau 3 epoch liên tiếp
SAVE_DIR = "./bartpho_vsec_best_model"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"


# ==========================================
# 2. NẠP DỮ LIỆU & CHIA TRAIN / VAL / TEST
# ==========================================
def load_vsec_data(jsonl_path="VSEC.jsonl", csv_path="vsec_sentences.csv"):
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path).dropna(subset=["input_text", "target_text"]).copy()
        if "has_error" not in df.columns or df["has_error"].isna().any():
            df["has_error"] = (
                df["input_text"].astype(str).str.strip()
                != df["target_text"].astype(str).str.strip()
            ).astype(int)
        return df[["input_text", "target_text", "has_error"]].reset_index(drop=True)

    rows = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            src, tgt, err = [], [], 0
            for ann in item.get("annotations", []):
                cur = ann["current_syllable"]
                alts = ann.get("alternative_syllables", [])
                cor = alts[0] if (not ann["is_correct"] and alts) else cur
                src.append(cur)
                tgt.append(cor)
                if not ann["is_correct"]:
                    err += 1
            rows.append({
                "input_text": " ".join(src),
                "target_text": " ".join(tgt),
                "has_error": 1 if err > 0 else 0,
            })
    return pd.DataFrame(rows)


def split_dataset(df):
    train_df, temp_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["has_error"]
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.5, random_state=42, stratify=temp_df["has_error"]
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


class VSECSeq2SeqDataset(Dataset):
    def __init__(self, inputs, targets, tokenizer, max_len=128):
        self.inputs = list(inputs)
        self.targets = list(targets)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        src_text = str(self.inputs[idx])
        tgt_text = str(self.targets[idx])

        model_inputs = self.tokenizer(
            src_text,
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        labels = self.tokenizer(
            text_target=tgt_text,
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )["input_ids"].squeeze(0)

        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            "input_ids": model_inputs["input_ids"].squeeze(0),
            "attention_mask": model_inputs["attention_mask"].squeeze(0),
            "labels": labels,
        }


# ==========================================
# 3. HUẤN LUYỆN TRÊN GPU
# ==========================================
def train_on_gpu(train_df, val_df):
    assert DEVICE.type == "cuda", "Không phát hiện GPU CUDA!"
    print(f"GPU: {torch.cuda.get_device_name(0)} | AMP FP16: {USE_AMP} | Epochs: {EPOCHS}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(DEVICE)

    train_loader = DataLoader(
        VSECSeq2SeqDataset(train_df["input_text"], train_df["target_text"], tokenizer, MAX_LEN),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
    )
    val_loader = DataLoader(
        VSECSeq2SeqDataset(val_df["input_text"], val_df["target_text"], tokenizer, MAX_LEN),
        batch_size=BATCH_SIZE,
        num_workers=0,
        pin_memory=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    total_steps = (len(train_loader) // GRAD_ACCUM + 1) * EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)

    best_val_loss = float("inf")
    no_improve_epochs = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.0
        optimizer.zero_grad()

        for step, batch in enumerate(tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS} [Train]"), start=1):
            input_ids = batch["input_ids"].to(DEVICE, non_blocking=True)
            attention_mask = batch["attention_mask"].to(DEVICE, non_blocking=True)
            labels = batch["labels"].to(DEVICE, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=USE_AMP):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                loss = outputs.loss / GRAD_ACCUM

            scaler.scale(loss).backward()

            if step % GRAD_ACCUM == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()

            train_loss += outputs.loss.item()

        avg_train_loss = train_loss / len(train_loader)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(DEVICE, non_blocking=True)
                attention_mask = batch["attention_mask"].to(DEVICE, non_blocking=True)
                labels = batch["labels"].to(DEVICE, non_blocking=True)

                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=USE_AMP):
                    outputs = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                    )
                val_loss += outputs.loss.item()

        avg_val_loss = val_loss / len(val_loader)
        peak_vram = torch.cuda.max_memory_allocated(DEVICE) / (1024 ** 2)
        current_lr = scheduler.get_last_lr()[0]
        print(
            f"Epoch {epoch}: Train Loss={avg_train_loss:.4f} | Val Loss={avg_val_loss:.4f} "
            f"| LR={current_lr:.2e} | Peak VRAM={peak_vram:.0f} MB"
        )

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            no_improve_epochs = 0
            os.makedirs(SAVE_DIR, exist_ok=True)
            model.save_pretrained(SAVE_DIR)
            tokenizer.save_pretrained(SAVE_DIR)
            print(f"--> Lưu model tốt nhất (Val Loss={best_val_loss:.4f}) tại {SAVE_DIR}")
        else:
            no_improve_epochs += 1
            if no_improve_epochs >= PATIENCE:
                print(f"--> Dừng sớm vì Val Loss không cải thiện sau {PATIENCE} epoch.")
                break


# ==========================================
# 4. PHÁT HIỆN, SỬA LỖI & ĐÁNH GIÁ TẬP TEST
# ==========================================
def edit_distance(a: str, b: str) -> int:
    return difflib.SequenceMatcher(None, a, b).quick_ratio() and sum(
        1 for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b).get_opcodes()
        if tag != "equal"
    )


class GPUSpellChecker:
    def __init__(self, model_dir=SAVE_DIR):
        self.device = DEVICE
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=False)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_dir).to(self.device)
        self.model.eval()

    def predict_batch(self, sentences, batch_size=16, num_beams=5):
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


def evaluate_on_test(checker: GPUSpellChecker, test_df: pd.DataFrame, num_beams: int = 5):
    inputs = test_df["input_text"].astype(str).tolist()
    targets = test_df["target_text"].astype(str).tolist()
    preds = checker.predict_batch(inputs, batch_size=16, num_beams=num_beams)

    exact_matches = sum(1 for p, t in zip(preds, targets) if p.strip() == t.strip())
    exact_acc = exact_matches / max(len(targets), 1)

    # Đánh giá phát hiện lỗi ở mức câu (pred_has_error vs gold_has_error)
    tp = fp = fn = 0
    total_chars = 0
    char_diff_ops = 0

    for inp, pred, tgt in zip(inputs, preds, targets):
        gold_err = inp.strip() != tgt.strip()
        pred_err = inp.strip() != pred.strip()
        if gold_err and pred_err:
            tp += 1
        elif not gold_err and pred_err:
            fp += 1
        elif gold_err and not pred_err:
            fn += 1

        total_chars += max(len(tgt), 1)
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, pred, tgt).get_opcodes():
            if tag == "replace":
                char_diff_ops += max(i2 - i1, j2 - j1)
            elif tag in ("delete", "insert"):
                char_diff_ops += max(i2 - i1, j2 - j1)

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)
    cer = char_diff_ops / max(total_chars, 1)

    print("=" * 60)
    print(f"KẾT QUẢ ĐÁNH GIÁ TẬP TEST ({len(targets)} câu, beams={num_beams}):")
    print(f"  - Sentence Exact Match : {exact_acc * 100:.2f}% ({exact_matches}/{len(targets)})")
    print(f"  - Character Error Rate : {cer * 100:.2f}% (thấp hơn càng tốt)")
    print(f"  - Detection Precision  : {precision * 100:.2f}%")
    print(f"  - Detection Recall     : {recall * 100:.2f}%")
    print(f"  - Detection F1-score   : {f1 * 100:.2f}%")
    print("=" * 60)


# ==========================================
# 5. THỰC THI
# ==========================================
if __name__ == "__main__":
    df_vsec = load_vsec_data(jsonl_path="VSEC.jsonl", csv_path="vsec_sentences.csv")
    _, val_df, test_df = split_dataset(df_vsec)

    if not os.path.exists(os.path.join(SAVE_DIR, "config.json")):
        train_df, _, _ = split_dataset(df_vsec)
        train_on_gpu(train_df, val_df)

    checker = GPUSpellChecker(SAVE_DIR)
    evaluate_on_test(checker, test_df, num_beams=5)

    samples = [
        "Chiến lược đều chỉnh giá bán sản phẩm mới.",
        "Hôm lay tôi đi học ở trường đại học.",
        "Chính phủ ban hành nhiều chính sách hỗ trợ doanh nghiệp.",
    ]
    for s in samples:
        res = checker.detect_and_correct(s, num_beams=5)
        print("-" * 50)
        print("Câu gốc   :", res["original"])
        print("Câu sửa   :", res["corrected"])
        print("Phát hiện :", res["errors"] if res["has_error"] else "Không có lỗi")