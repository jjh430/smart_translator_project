"""프로젝트 전체에서 공통으로 사용하는 설정값을 관리하는 파일입니다."""

from pathlib import Path

# 현재 config.py 파일의 상위 폴더(src)의 상위 폴더를 프로젝트 루트로 지정합니다.
# 예: smart_translator_project/src/config.py -> smart_translator_project 폴더에 저장
BASE_DIR = Path(__file__).resolve().parent.parent

# 학습 데이터 TXT 파일 경로를 지정합니다. (ko\ten 탭 구분, AI Hub 병렬 데이터에서 샘플링됨)
DATA_PATH = BASE_DIR / "data" / "ko_en.txt"

# 학습된 PyTorch 모델 파일이 저장될 경로를 지정합니다.
MODEL_PATH = BASE_DIR / "models" / "smart_translator.pt"

# 문자 사전, 문장 최대 길이, 하이퍼파라미터 등 메타 정보를 함께 저장할 경로입니다.
META_PATH = BASE_DIR / "models" / "translator_meta.pt"

# 인코더와 디코더의 임베딩 차원입니다.
# 문자를 정수로 바꾼 뒤, 이 정수를 벡터 공간으로 변환할 때 사용하는 크기입니다.
EMBED_SIZE = 64

# RNN의 은닉 상태 차원입니다.
# 값이 클수록 표현력이 커질 수 있지만 학습 시간이 증가할 수 있습니다.
HIDDEN_SIZE = 128

# Transformer 인코더/디코더 입력이 가질 수 있는 최대 길이(문자 수)입니다.
# "<EN2KO> " / "<KO2EN> " 같은 방향 토큰(8자)이 문장 앞에 붙는 것까지 감안해 여유있게 설정합니다.
MAX_SEQ_LEN = 100

# Transformer Block을 몇 겹 쌓을지 결정합니다. (인코더/디코더 각각)
TRANSFORMER_DEPTH = 4

# Multi-Head Attention의 head 개수입니다. EMBED_SIZE는 이 값으로 나누어떨어져야 합니다.
TRANSFORMER_HEADS = 8

# 학습 반복 횟수입니다.
# 강의교안의 MY_EPOCH 개념에 해당하며, 데이터 전체를 몇 번 반복 학습할지 결정합니다.
# (참고: 데이터가 74쌍일 때는 120이 적당했지만, 지금은 20,000쌍이라 총 학습량이 훨씬 크므로 낮춰서 시작합니다.
#  결과를 보고 loss가 더 안 떨어지면 늘려도 됩니다.)
EPOCHS = 15

# 한 번에 학습할 데이터 묶음 크기입니다.
# 데이터가 20,000쌍으로 커졌으므로, 배치를 키워 전체 배치 수(=반복 횟수)를 줄여 속도를 높입니다.
BATCH_SIZE = 64

# 학습률입니다.
# 옵티마이저가 가중치를 얼마나 크게 수정할지 결정합니다.
LEARNING_RATE = 0.003

# 번역 결과를 생성할 때 최대 몇 글자까지 만들지 결정합니다.
MAX_OUTPUT_LEN = 60

# 특수 토큰입니다.
# PAD는 길이를 맞추기 위한 빈 칸, SOS는 디코더 시작, EOS는 문장 종료, UNK는 사전에 없는 문자입니다.
PAD_TOKEN = "<PAD>"
SOS_TOKEN = "<SOS>"
EOS_TOKEN = "<EOS>"
UNK_TOKEN = "<UNK>"