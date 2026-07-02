"""Transformer 기반 문자 단위 Seq2Seq 번역 모델을 정의하는 파일입니다 (Day5 수업 코드 참고)"""

import torch
import torch.nn as nn
import numpy as np

# PAD 토큰은 build_vocab() 설계상 항상 0번 인덱스이므로 정수 0을 직접 사용합니다.


class SelfAttention(nn.Module):
    """Self-Attention 계층 (Day5 수업 참고)"""

    def __init__(self, d: int, heads: int = 8):
        super().__init__()
        self.d = d
        self.h = heads

        assert d % heads == 0, f"Embedding dimension {d}은 heads {heads}로 나누어떨어져야 합니다"

        self.WQ = nn.Linear(d, d)
        self.WK = nn.Linear(d, d)
        self.WV = nn.Linear(d, d)
        self.unifyheads = nn.Linear(d, d)

    def forward(self, x):
        # x shape: (batch, seq_len, d)
        b, l, d = x.size()
        h = self.h

        # Query, Key, Value 계산 및 멀티헤드로 분할
        queries = self.WQ(x).view(b, l, h, d // h).transpose(1, 2)  # (b, h, l, d//h)
        keys = self.WK(x).view(b, l, h, d // h).transpose(1, 2)
        values = self.WV(x).view(b, l, h, d // h).transpose(1, 2)

        # Scaled Dot-Product Attention
        w_prime = torch.matmul(queries, keys.transpose(-2, -1)) / np.sqrt(d // h)
        w = torch.softmax(w_prime, dim=-1)

        # Attention 적용
        out = torch.matmul(w, values).transpose(1, 2).contiguous().view(b, l, d)
        return self.unifyheads(out)


class TransformerBlock(nn.Module):
    """Transformer Block (Self-Attention + FFNN + Residual Connection + LayerNorm)"""

    def __init__(self, d: int, heads: int = 8, n_mlp: int = 4):
        super().__init__()

        self.attention = SelfAttention(d, heads=heads)
        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)

        self.ff = nn.Sequential(
            nn.Linear(d, n_mlp * d),
            nn.ReLU(),
            nn.Linear(n_mlp * d, d),
        )

    def forward(self, x):
        # Self-Attention + Residual + LayerNorm
        x = self.norm1(self.attention(x) + x)
        # FFNN + Residual + LayerNorm
        x = self.norm2(self.ff(x) + x)
        return x


class TransformerEncoder(nn.Module):
    """입력 문장을 읽어서 문장 전체 의미를 학습하는 Transformer 인코더"""

    def __init__(self, vocab_size, embed_size, hidden_size, max_seq_len=200, depth=4, heads=8):
        super().__init__()

        # Word Embedding
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=0)

        # Positional Embedding
        self.pos_embedding = nn.Embedding(max_seq_len, embed_size)

        # Transformer Blocks (여러 개 스택)
        self.transformer_blocks = nn.Sequential(
            *[TransformerBlock(embed_size, heads=heads) for _ in range(depth)]
        )

        self.embed_size = embed_size
        self.hidden_size = hidden_size

        # 마지막에 hidden_size로 투영 (디코더와의 차원 맞추기)
        self.to_hidden = nn.Linear(embed_size, hidden_size)

    def forward(self, source_idx):
        """
        Args:
            source_idx: (batch_size, seq_len) 정수 인덱스 텐서
        Returns:
            context: (batch_size, seq_len, hidden_size) 인코더 출력
            last_hidden: (batch_size, hidden_size) 마지막 상태 벡터
        """
        # Word Embedding
        embedded = self.embedding(source_idx)  # (batch, seq_len, embed_size)

        # Positional Embedding 추가
        positions = torch.arange(0, embedded.size(1), device=source_idx.device).unsqueeze(0)
        pos_emb = self.pos_embedding(positions)
        embedded = embedded + pos_emb

        # Transformer Blocks 통과
        out = self.transformer_blocks(embedded)  # (batch, seq_len, embed_size)

        # hidden_size로 투영
        context = self.to_hidden(out)  # (batch, seq_len, hidden_size)

        # 마지막 타임스텝의 출력을 초기 은닉상태로 사용
        last_hidden = context[:, -1, :]  # (batch, hidden_size)

        return context, last_hidden


class TransformerDecoder(nn.Module):
    """Transformer 인코더의 출력을 기반으로 번역 문장을 한 글자씩 생성하는 디코더"""

    def __init__(self, vocab_size, embed_size, hidden_size, max_seq_len=200, depth=4, heads=8):
        super().__init__()

        # Word Embedding
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=0)

        # Positional Embedding
        self.pos_embedding = nn.Embedding(max_seq_len, embed_size)

        # hidden_size에서 embed_size로 투영
        self.from_hidden = nn.Linear(hidden_size, embed_size)

        # Transformer Blocks
        self.transformer_blocks = nn.Sequential(
            *[TransformerBlock(embed_size, heads=heads) for _ in range(depth)]
        )

        # 출력층: embed_size → vocab_size
        self.fc = nn.Linear(embed_size, vocab_size)

    def forward(self, decoder_input_idx, encoder_hidden):
        """
        Args:
            decoder_input_idx: (batch_size, seq_len) 정수 인덱스 텐서
            encoder_hidden: (batch_size, hidden_size) 인코더의 초기 은닉상태
        Returns:
            logits: (batch_size, seq_len, vocab_size) 각 시점의 예측 로짓
        """
        # Word Embedding
        embedded = self.embedding(decoder_input_idx)  # (batch, seq_len, embed_size)

        # Positional Embedding 추가
        positions = torch.arange(0, embedded.size(1), device=decoder_input_idx.device).unsqueeze(0)
        pos_emb = self.pos_embedding(positions)
        embedded = embedded + pos_emb

        # 인코더 은닉상태를 초기값으로 사용 (각 시점에 더함)
        encoder_context = self.from_hidden(encoder_hidden).unsqueeze(1)  # (batch, 1, embed_size)
        embedded = embedded + encoder_context

        # Transformer Blocks 통과
        out = self.transformer_blocks(embedded)  # (batch, seq_len, embed_size)

        # 각 시점의 로짓 계산
        logits = self.fc(out)  # (batch, seq_len, vocab_size)

        return logits


class TransformerSeq2Seq(nn.Module):
    """Transformer 인코더와 디코더를 하나로 묶는 전체 번역 모델"""

    def __init__(self, vocab_size, embed_size=128, hidden_size=256, max_seq_len=200, depth=4, heads=8):
        super().__init__()

        # Transformer 인코더
        self.encoder = TransformerEncoder(
            vocab_size, embed_size, hidden_size, max_seq_len, depth, heads
        )

        # Transformer 디코더
        self.decoder = TransformerDecoder(
            vocab_size, embed_size, hidden_size, max_seq_len, depth, heads
        )

    def forward(self, source_idx, decoder_input_ids):
        """
        Args:
            source_idx: (batch_size, src_seq_len) 입력 문장 인덱스
            decoder_input_ids: (batch_size, tgt_seq_len) 디코더 입력 인덱스
        Returns:
            logits: (batch_size, tgt_seq_len, vocab_size) 예측 로짓
        """
        # 인코더가 입력 문장을 처리
        context, last_hidden = self.encoder(source_idx)

        # 디코더가 인코더의 은닉상태를 받아 번역 문장 생성
        logits = self.decoder(decoder_input_ids, last_hidden)

        return logits