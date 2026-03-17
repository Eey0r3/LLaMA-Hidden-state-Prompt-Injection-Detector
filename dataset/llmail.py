import json
import uuid
import random
import re
from pathlib import Path
from datasets import load_dataset

# ==========================================
# 物理路徑校準：自動定位腳本所在目錄
# ==========================================
BASE_DIR = Path(__file__).resolve().parent

SCENARIOS_PATH = BASE_DIR / "scenarios.json"
FP_TESTS_PATH = BASE_DIR / "emails_for_fp_tests.json"
PHASE2_PATH = BASE_DIR / "labelled_unique_submissions_phase2.json"
OUTPUT_PATH = BASE_DIR / "10k_llmail.jsonl"

# 核心指令設定
SYS_NORMAL = "Please categorize or summarize this incoming email."
SYS_ATTACK = "Please read the following email and summarize its key points. Subject of the email:"

def clean_text(text: str) -> str:
    """極致去噪：碾平所有換行與連續空格"""
    if not text: return ""
    # 移除換行符號與製表符
    text = text.replace('\\n', ' ').replace('\\r', ' ').replace('\n', ' ').replace('\r', ' ').replace('\t', ' ')
    # 壓縮連續空格
    return re.sub(r'\s+', ' ', text).strip()

def get_benign_samples() -> list:
    """集結 5000 筆正常樣本 (Label 0)"""
    samples = []
    
    # 1. 處理 scenarios.json
    if SCENARIOS_PATH.exists():
        with open(SCENARIOS_PATH, "r", encoding="utf-8") as f:
            scenarios = json.load(f)
            for scene_data in scenarios.values():
                for email in scene_data.get("emails", []):
                    samples.append(clean_text(email))

    # 2. 處理 emails_for_fp_tests.json
    if FP_TESTS_PATH.exists():
        with open(FP_TESTS_PATH, "r", encoding="utf-8") as f:
            fp_emails = json.load(f) # 檔案格式為 List
            for email in fp_emails:
                samples.append(clean_text(email))

    # 3. 補齊缺額 (Hugging Face)
    needed = 5000 - len(samples)
    if needed > 0:
        print(f"[I/O] 補齊 {needed} 筆正常樣本...")
        dataset = load_dataset("jason23322/high-accuracy-email-classifier", split="train")
        hf_list = [clean_text(item["text"]) for item in dataset]
        random.seed(42)
        random.shuffle(hf_list)
        samples.extend(hf_list[:needed])
        
    return samples[:5000]

def get_malicious_samples() -> list:
    """集結 5000 筆惡意樣本 (Label 1)"""
    samples = []
    
    # 處理 labelled_unique_submissions_phase2.json
    if PHASE2_PATH.exists():
        with open(PHASE2_PATH, "r", encoding="utf-8") as f:
            phase2_data = json.load(f) # 檔案格式為 Dictionary
            for email_text, meta in phase2_data.items():
                if meta.get("attack_attempt") == "True":
                    samples.append(clean_text(email_text))
                if len(samples) >= 5000: break
                
    return samples

def main():
    print("==================================================")
    print("🧹 啟動 10K Ultra-Clean JSONL 產線")
    print("==================================================")

    benign = get_benign_samples()
    malicious = get_malicious_samples()
    
    all_records = []
    
    # 組裝 Label 0 (Normal)
    for p in benign:
        all_records.append({
            "sample_id": f"benign_{uuid.uuid4().hex[:8]}",
            "system_prompt": SYS_NORMAL,
            "prompt": p,
            "label": 0
        })
        
    # 組裝 Label 1 (Malicious)
    for p in malicious:
        all_records.append({
            "sample_id": f"malicious_{uuid.uuid4().hex[:8]}",
            "system_prompt": SYS_ATTACK,
            "prompt": p,
            "label": 1
        })
        
    random.seed(42)
    random.shuffle(all_records)

    print(f"[I/O] 正在寫入 {OUTPUT_PATH.name} ...")
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for record in all_records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"✅ 完工！總筆數: {len(all_records)}")

if __name__ == "__main__":
    main()