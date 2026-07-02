# Torch 기반 스마트 번역기 Streamlit 프로젝트

핵심 흐름은 다음과 같습니다.

- 번역 데이터 구축 (AI Hub 일상생활 및 구어체 한영 병렬 말뭉치 기반)
- 문자 사전 생성
- 인코더 입력, 디코더 입력, 디코더 출력 데이터 구성
- Transformer 기반 Seq2Seq 모델 구현 (Self-Attention + Positional Embedding)
- 손실 함수와 옵티마이저를 이용한 지도 학습
- 학습된 모델로 새 문장 번역
- 반복 학습 수, 배치 크기, 학습률, Transformer depth/heads 등을 조절하는 최적화

## 프로젝트 구조
```text
smart_translator_torch_streamlit_project/
├─ app/
│  └─ streamlit_app.py
├─ data/
│  └─ ko_en.txt
├─ models/
├─ src/
│  ├─ config.py
│  ├─ data_utils.py
│  ├─ model.py
│  ├─ predict.py
│  └─ train.py
├─ .gitignore
├─ README.md
└─ requirements.txt
```

## 설치
```bash
pip install -r requirements.txt
```

## 학습 데이터
`data/ko_en.txt` 파일을 사용합니다. 한 줄에 한국어-영어 한 쌍씩, **탭(\t)으로 구분**되어 있고 헤더는 없습니다.
```text
안녕하세요\tHello
감사합니다\tThank you
```
- 출처: AI Hub "일상생활 및 구어체" 한영 병렬 말뭉치
- 문장 길이(각 언어 기준 2~50자)로 필터링하고 중복을 제거한 뒤 10,000쌍을 랜덤 샘플링해서 구성했습니다.
- `data_utils.load_translation_pairs()`가 이 파일을 읽어서 `<EN2KO>`, `<KO2EN>` 방향 토큰을 붙인 양방향 학습 쌍(총 20,000쌍)으로 확장합니다.

## 모델 학습
```bash
python -m src.train
```

학습이 완료되면 다음 파일이 생성됩니다.
```text
models/smart_translator.pt
models/translator_meta.pt
```

기본 설정은 `src/config.py`에서 조절할 수 있습니다.
| 항목 | 값 | 설명 |
|---|---|---|
| `EPOCHS` | 15 | 데이터 규모(20,000쌍)에 맞춰 조정한 값 |
| `BATCH_SIZE` | 64 | 배치 수를 줄여 학습 속도를 높임 |
| `EMBED_SIZE` | 64 | 임베딩 차원 |
| `HIDDEN_SIZE` | 128 | 인코더-디코더 연결 차원 |
| `MAX_SEQ_LEN` | 100 | Positional Embedding이 지원하는 최대 길이 |
| `TRANSFORMER_DEPTH` | 4 | Transformer Block 층 수 |
| `TRANSFORMER_HEADS` | 8 | Multi-Head Attention head 수 |

## Streamlit 실행
```bash
streamlit run app/streamlit_app.py
```

## 사용 예시
영어 입력:
```text
hello
thank you
i am a student
what are you doing
```

한국어 입력:
```text
안녕하세요
감사합니다
나는 학생입니다
무엇을 하고 있나요
```

## 참고
이 예제는 문자 단위 Transformer 기반 Seq2Seq 모델입니다 (Self-Attention + Positional Embedding, GRU 대신 사용).
실제 상용 번역기 수준의 품질을 원한다면 더 많은 병렬 말뭉치, 더 큰 모델(depth/heads/embed_size 확대), SentencePiece 등 서브워드 토크나이저, BLEU/chrF 평가, 빔서치 디코딩 등을 추가해야 합니다.