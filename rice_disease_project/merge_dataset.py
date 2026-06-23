import os
import shutil
from pathlib import Path

# ==================================================
# ตั้งค่า: เปลี่ยน path นี้ให้ตรงกับโฟลเดอร์ของคุณ
# ==================================================
SOURCE_DIR = r"G:\GPA\ีรฏโ"
OUTPUT_DIR = r"G:\GPA\rice_dataset_clean"
# ==================================================

# แมปโฟลเดอร์ซ้ำ → ชื่อคลาสเดียว
MERGE_MAP = {
    "Blast":                "Blast",
    "Leaf Blast":           "Blast",
    "Brownspot":            "Brown_Spot",
    "Brown Spot":           "Brown_Spot",
    "Bacterialblight":      "Bacterial_Blight",
    "Bacterial Leaf Blight":"Bacterial_Blight",
    "Tungro":               "Tungro",
    "Leaf scald":           "Leaf_Scald",
    "Sheath Blight":        "Sheath_Blight",
    "Healthy Rice Leaf":    "Healthy",
}

VALID_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def merge_folders():
    source = Path(SOURCE_DIR)
    output = Path(OUTPUT_DIR)

    if not source.exists():
        print(f"❌ ไม่พบโฟลเดอร์: {source}")
        return

    # สรุปก่อนทำ
    print("=" * 50)
    print("📁 โฟลเดอร์ที่พบ:")
    found = []
    for folder in sorted(source.iterdir()):
        if folder.is_dir():
            count = sum(1 for f in folder.iterdir() if f.suffix.lower() in VALID_EXT)
            mapped = MERGE_MAP.get(folder.name, "❓ ไม่รู้จัก")
            found.append((folder.name, count, mapped))
            print(f"  {folder.name:<25} {count:>5} ภาพ  →  {mapped}")

    print("=" * 50)

    # ถามยืนยัน
    confirm = input("\nดำเนินการรวมโฟลเดอร์? (y/n): ").strip().lower()
    if confirm != "y":
        print("❌ ยกเลิก")
        return

    # สร้างโฟลเดอร์ output
    output.mkdir(parents=True, exist_ok=True)

    stats = {}

    for folder in sorted(source.iterdir()):
        if not folder.is_dir():
            continue

        target_name = MERGE_MAP.get(folder.name)
        if not target_name:
            print(f"⚠️  ข้าม: '{folder.name}' (ไม่มีใน MERGE_MAP)")
            continue

        target_dir = output / target_name
        target_dir.mkdir(parents=True, exist_ok=True)

        images = [f for f in folder.iterdir() if f.suffix.lower() in VALID_EXT]
        copied = 0

        for img in images:
            dest = target_dir / img.name
            # ถ้าชื่อไฟล์ซ้ำ ให้เพิ่ม prefix ชื่อโฟลเดอร์เดิม
            if dest.exists():
                dest = target_dir / f"{folder.name}_{img.name}"
            shutil.copy2(img, dest)
            copied += 1

        stats[target_name] = stats.get(target_name, 0) + copied
        print(f"✅ {folder.name:<25} → {target_name}  ({copied} ภาพ)")

    # สรุปผล
    print("\n" + "=" * 50)
    print("📊 สรุปผลลัพธ์:")
    total = 0
    for cls, count in sorted(stats.items()):
        print(f"  {cls:<25} {count:>5} ภาพ")
        total += count
    print(f"  {'รวมทั้งหมด':<25} {total:>5} ภาพ")
    print("=" * 50)
    print(f"\n✅ เสร็จแล้ว! โฟลเดอร์ผลลัพธ์: {output}")


if __name__ == "__main__":
    merge_folders()