import shutil
from pathlib import Path
from data import DATA

out = Path("sample_images")
out.mkdir(exist_ok=True)

for label in ["NORMAL", "PNEUMONIA"]:
    files = sorted((DATA / "test" / label).glob("*.jpeg"))[:3]
    for i, f in enumerate(files, 1):
        shutil.copy(f, out / f"{label}_{i}.jpeg")

print("Saved in:", out.resolve())