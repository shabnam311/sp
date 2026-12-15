from pathlib import Path
from datasets import load_from_disk

ROOT = Path(__file__).resolve().parent
ds = load_from_disk(str(ROOT / "sdqa_dataset"))
splits = list(ds.keys())
base = ds["usa"]["prompt"]

all_match = True
for s in splits:
    prompts = ds[s]["prompt"]
    mismatches = [i for i, (a, b) in enumerate(zip(base, prompts)) if a != b]
    print(s, "rows:", len(prompts), "mismatches vs usa:", len(mismatches))
    if mismatches:
        all_match = False
        print("  first few mismatch rows:", mismatches[:5])

print("ALL ALIGNED" if all_match else "SOME SPLITS DIFFER, investigate")
