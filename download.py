from pathlib import Path
from datasets import load_dataset

ROOT = Path(__file__).resolve().parent

ds = load_dataset(
    "hlt-lab/voicebench",
    "sd-qa",
    cache_dir=str(ROOT / "hf_cache"),
)

# Save a copy in a clean, reusable format inside the repo folder
ds.save_to_disk(str(ROOT / "sdqa_dataset"))

print(ds)
print(ds["usa"]["prompt"][0], "|", ds["usa"]["reference"][0])
