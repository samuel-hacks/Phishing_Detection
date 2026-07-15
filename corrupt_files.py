"""
Pre-scan for corrupt/truncated images that crash PIL at the C level.
Run this BEFORE fine-tuning to find and remove bad files.
"""
from pathlib import Path
from PIL import Image, ImageFile

REPO_ROOT  = Path(__file__).parent
PHISH_DIR  = REPO_ROOT / "phish_sample_30k"
BENIGN_DIR = REPO_ROOT / "benign_sample_30k"

def check_folder(base: Path, label: str):
    bad = []
    checked = 0
    for folder in base.iterdir():
        if not folder.is_dir():
            continue
        shot = folder / "shot.png"
        if not shot.exists():
            continue
        checked += 1
        try:
            with Image.open(shot) as img:
                img.verify()   # checks file integrity without full decode
            # re-open and force full decode (verify() doesn't catch everything)
            with Image.open(shot) as img:
                img.convert("RGB").load()
        except Exception as e:
            bad.append((str(shot), str(e)))
        if checked % 2000 == 0:
            print(f"  [{label}] checked {checked:,}  |  bad so far: {len(bad)}", end="\r")
    print(f"  [{label}] checked {checked:,}  |  bad found: {len(bad)}          ")
    return bad

print("Scanning phishing images...")
bad_phish = check_folder(PHISH_DIR, "phishing")

print("\nScanning benign images...")
bad_benign = check_folder(BENIGN_DIR, "benign")

all_bad = bad_phish + bad_benign
print(f"\n\nTotal corrupt images found: {len(all_bad)}")
if all_bad:
    print("\nFirst 20 bad files:")
    for path, err in all_bad[:20]:
        print(f"  {path}\n    → {err}")

    with open(REPO_ROOT / "corrupt_images.txt", "w") as f:
        for path, err in all_bad:
            f.write(f"{path}\t{err}\n")
    print(f"\nFull list written to: {REPO_ROOT / 'corrupt_images.txt'}")
else:
    print("\nNo corrupt images found — crash may have a different cause.")