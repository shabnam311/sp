# Phase 2 run manifest (2026-12-19, 17:51-19:07 IST)
Frozen plan commit: aea97b5
Decoding: greedy, temperature 0, seed 42, think=False (see README)

## Ollama
ollama version is 0.40.24
NAME          ID              SIZE      MODIFIED   
gemma3:12b    b92b218582c5    8.2 GB    3 days ago    
qwen3:14b     bdbd181c33f2    9.3 GB    3 days ago    
mistral:7b    6577803aa9a0    4.4 GB    3 days ago    

## Python
Python 3.10.22
aiohappyeyeballs==2.7.1
aiohttp==3.14.5
aiosignal==1.4.0
annotated-doc==0.0.6
annotated-types==0.8.0
anyio==4.16.0
async-timeout==5.0.1
attrs==26.1.0
audioread==3.1.0
av==17.1.0
blis==1.3.4
catalogue==2.0.10
certifi==2026.11.20
cffi==2.1.1
charset-normalizer==3.5.3
click==8.5.1
cloudpathlib==0.26.0
cloudpickle==3.1.3
coloredlogs==15.0.1
confection==1.3.4
ctranslate2==4.9.2
cymem==2.0.16
datasets==3.6.0
decorator==5.3.2
dill==0.3.8
en_core_web_sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl#sha256=1932429db727d4bff3deed6b34cfc05df17794f4a52eeb26cf8928f7c1a0fb85
exceptiongroup==1.3.2
faster-whisper==1.2.1
filelock==4.1.0
flatbuffers==26.12.11
formulaic==1.2.2
frozenlist==1.8.0
fsspec==2025.3.0
h11==0.16.0
hf-xet==1.8.2
httpcore==1.0.9
httpcore2==2.14.0
httpx==0.29.0
httpx2==2.14.0
huggingface_hub==0.36.2
humanfriendly==10.1
idna==3.22
indic_numtowords==1.1.0
interface_meta==2.0.1
Jinja2==3.1.6
jiwer==4.0.0
joblib==1.6.0
lazy-loader==0.6
librosa==0.11.0
llvmlite==0.50.0
markdown-it-py==4.4.0
MarkupSafe==3.0.4
mdurl==0.1.2
more-itertools==11.1.0
mpmath==1.3.0
msgpack==1.2.4
multidict==7.1.0
multiprocess==0.70.16
murmurhash==1.0.16
narwhals==2.30.0
networkx==3.4.2
numba==0.68.1
numpy==2.2.6
nvidia-cublas-cu12==12.1.3.1
nvidia-cuda-cupti-cu12==12.1.105
nvidia-cuda-nvrtc-cu12==12.1.105
nvidia-cuda-runtime-cu12==12.1.105
nvidia-cudnn-cu12==9.1.0.70
nvidia-cufft-cu12==11.0.2.54
nvidia-curand-cu12==10.3.2.106
nvidia-cusolver-cu12==11.4.5.107
nvidia-cusparse-cu12==12.1.0.106
nvidia-nccl-cu12==2.21.5
nvidia-nvjitlink-cu12==12.9.86
nvidia-nvtx-cu12==12.1.105
ollama==0.6.5
onnxruntime==1.23.2
packaging @ file:///home/conda/feedstock_root/build_artifacts/bld/rattler-build_packaging_hc364b38_1795582404/work
pandas==2.3.3
patsy==1.0.3
platformdirs==4.12.4
pooch==1.9.0
preshed==3.0.16
propcache==0.5.4
protobuf==7.37.1
pyarrow==25.0.1
pycparser==3.11
pydantic==2.14.4
pydantic_core==2.50.5
Pygments==2.21.0
python-dateutil==3.0.0
pytz==2026.6
PyYAML==6.0.4
RapidFuzz==3.14.5
regex==2026.9.29
requests==2.34.2
rich==15.0.0
safetensors==0.8.0
scikit-learn==1.7.2
scipy==1.15.3
sentence-transformers==5.7.0
shellingham==1.5.4
six==1.17.0
smart_open==10.0.5
soundfile==0.14.0
soxr==1.2.0
spacy==3.8.18
spacy-legacy==3.0.12
spacy-loggers==1.0.5
srsly==2.5.6
statsmodels==0.15.0
sympy==1.13.1
text2num==3.1.0
thinc==8.3.14
threadpoolctl==3.8.0
tokenizers==0.22.2
torch==2.5.1+cu121
tqdm==4.70.1
transformers==4.57.6
triton==3.1.0
truststore==0.10.5
typer==0.29.1
typing-inspection==0.4.5
typing_extensions==4.16.0
tzdata==2026.6
urllib3==2.8.1
wasabi==1.1.3
weasel==1.1.0
whisper_normalizer==0.1.15
wrapt==2.5.2
xxhash==4.1.0
yarl==1.25.1

## GPUs
index, name, driver_version, memory.total [MiB]
0, NVIDIA RTX 6000 Ada Generation, 580.142, 49140 MiB
1, NVIDIA RTX 6000 Ada Generation, 580.142, 49140 MiB

## Step timings
START 1_asr Sat Dec 19 17:51:05 IST 2026
DONE_STEP 1_asr Sat Dec 19 18:10:47 IST 2026
START 2_scores Sat Dec 19 18:10:47 IST 2026
DONE_STEP 2_scores Sat Dec 19 18:15:34 IST 2026
START 3_qwen Sat Dec 19 18:15:34 IST 2026
DONE_STEP 3_qwen Sat Dec 19 18:36:53 IST 2026
START 4_gemma Sat Dec 19 18:36:53 IST 2026
DONE_STEP 4_gemma Sat Dec 19 18:54:52 IST 2026
START 5_judge Sat Dec 19 18:54:52 IST 2026
DONE_STEP 5_judge Sat Dec 19 19:07:33 IST 2026
START 6_string Sat Dec 19 19:07:33 IST 2026
DONE_STEP 6_string Sat Dec 19 19:07:40 IST 2026
