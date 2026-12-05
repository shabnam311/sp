from datasets import load_dataset

ds = load_dataset(
    "hlt-lab/voicebench",
    "sd-qa",
    cache_dir="D:/sp/hf_cache"
)

# Save a copy in a clean, reusable format inside your folder
ds.save_to_disk("D:/sp/sdqa_dataset")

print(ds)
print(ds["usa"][0]["prompt"], "|", ds["usa"][0]["reference"])