"""Unigram backend correctness.

SentencePiece-style Unigram tokenizer.json files (e.g. sarashina's
LlamaTokenizer upload: `model.type == "Unigram"`, Metaspace pre-tokenizer,
byte fallback). References mirror test_sentencepiece.py:

- HuggingFace `tokenizers` for tokenizer.json loading (the Unigram model's
  Viterbi DP, fuse-unk, and byte fallback are reproduced bit-exactly,
  including score ties — see the serde_json note in Cargo.toml).
- Raw `sentencepiece` for `Tokenizer.from_sentencepiece`, via golden token
  IDs captured from `SentencePieceProcessor.encode` (the fixture
  tests/fixtures/tiny_unigram.model is a unigram model trained with
  sentencepiece 0.2.2; sentencepiece itself is not a test dependency).
"""

import itertools
from pathlib import Path

import pytest
from tokenizers import AddedToken, Regex
from tokenizers import Tokenizer as HFTokenizer
from tokenizers import decoders, normalizers, pre_tokenizers
from tokenizers.models import Unigram

from gigatoken import BytesSource, Tokenizer

FIXTURES = Path(__file__).parent / "fixtures"


def _meta_decoder():
    return decoders.Sequence(
        [
            decoders.Replace("▁", " "),
            decoders.ByteFallback(),
            decoders.Fuse(),
        ]
    )


# ---------------------------------------------------------------------------
# tokenizer.json parity with HF tokenizers
# ---------------------------------------------------------------------------

# A sarashina-shaped model: specials up front, byte pieces, ▁ word-prefix
# pieces (incl. a boosted "▁▁" — Viterbi ties between "▁▁"+"▁" and "▁"+"▁▁"
# come out the HF way only when scores parse bit-identically, which is why
# the loader uses serde_json floats; see Cargo.toml), Metaspace(never),
# no normalizer.
_SARA_VOCAB = [
    ("<unk>", 0.0),
    ("<s>", 0.0),
    ("</s>", 0.0),
    *[(f"<0x{b:02X}>", 0.0) for b in range(256)],
    ("▁", -2.236529588699341),  # id 259
    ("▁▁", 2.0),  # id 260
    ("乞", -13.774557113647461),  # id 261
    ("こ", -10.953853607177734),  # id 262
    ("これは", -8.1),
    ("日本語の", -7.4),
    ("テスト", -6.3),
    ("です", -5.2),
    ("。", -4.0),
    ("▁world", -7.7),
    ("world", -8.8),
    ("Hello", -8.9),
    (",", -3.0),
    ("1", -5.5),
    ("12", -5.6),
]

_SARA_TEXTS = [
    "これは日本語のテストです。",
    "Hello,world これは テスト です。121",
    " spaces  everywhere  ",
    "乞   と",  # Viterbi score tie between "▁"+"▁▁" and "▁▁"+"▁"
    "   ",
    "?Um  乣丩cFtQ,`C9GzL#AeV<s>丠   丩",
    "<s>angled</s> markup</s>",
    "tab\there\nnewline",
    "",  # empty
    "▁ already marked",
    "乣丩",  # chars without pieces: byte fallback
    "⅐⅛⅑",
    "é",
    "こ" * 20,
]


def _pair(build_hf) -> tuple[HFTokenizer, Tokenizer]:
    """(HF reference, gigatoken) built from the SAME JSON text.

    Unigram Viterbi ties can be decided by the last ulp of a score, so both
    sides must parse scores identically. Building the HF reference via
    `from_str` (serde_json) matches gigatoken's loader exactly; a Python-side
    `models.Unigram(...)` list keeps raw doubles and resolves ties the
    other way when a literal lands between."
    """
    json_str = build_hf().to_str()
    return HFTokenizer.from_str(json_str), Tokenizer.from_json(json_str)


def _build_sara() -> HFTokenizer:
    hf = HFTokenizer(Unigram(_SARA_VOCAB, unk_id=0, byte_fallback=True))
    hf.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="never", split=False)
    hf.add_tokens([AddedToken("<s>", normalized=False, special=True), AddedToken("</s>", normalized=False, special=True)])
    return hf


def test_sarashina_shape_parity():
    hf_ref, tok = _pair(_build_sara)
    for text in _SARA_TEXTS:
        assert tok.encode(text).tolist() == hf_ref.encode(text).ids, f"mismatch for {text!r}"


def test_sarashina_shape_decode_parity():
    def build() -> HFTokenizer:
        hf = _build_sara()
        hf.decoder = _meta_decoder()
        return hf

    hf_ref, tok = _pair(build)
    for text in _SARA_TEXTS:
        ids = hf_ref.encode(text).ids
        assert tok.decode(ids) == hf_ref.decode(ids, skip_special_tokens=False).encode()


def test_batch_serial_parallel_and_list():
    hf_ref, tok = _pair(_build_sara)
    want = [hf_ref.encode(t).ids for t in _SARA_TEXTS]
    assert tok.encode_batch(_SARA_TEXTS, parallel=True).to_list() == want
    assert tok.encode_batch(_SARA_TEXTS, parallel=False).to_list() == want
    assert tok.encode_batch_list(_SARA_TEXTS) == want


def test_bytes_source_separator_matches_presplit():
    _, tok = _pair(_build_sara)
    docs = [t for t in _SARA_TEXTS if t]  # the separator split skips empty documents
    blob = "<SEP>".join(docs).encode()
    got = tok.encode_batch(BytesSource([blob], separator=b"<SEP>"))
    assert got.tolist() == tok.encode_batch(docs).tolist()


# ---------------------------------------------------------------------------
# Metaspace / normalizer feature matrix (synthetic tokenizers, no downloads)
# ---------------------------------------------------------------------------

_U_VOCAB = [
    ("<unk>", 0.0),
    *[(f"<0x{b:02X}>", 0.0) for b in range(256)],
    ("▁", -2.0),
    ("H", -3.0),
    ("i", -4.0),
    ("Hi", -1.0),
    ("▁Hi", -0.5),
]
_MATRIX_TEXTS = ["Hi Hi", " Hi", "Hi  Hi", "Hi<s>Hi", "<s>Hi", "Hi <s> Hi", "▁Hi", "", " "]


@pytest.mark.parametrize(
    "scheme,split,lstrip,rstrip,normalized",
    list(itertools.product(["never", "always", "first"], [False], [False, True], [False, True], [False, True])),
)
def test_metaspace_added_token_matrix(scheme, split, lstrip, rstrip, normalized):
    hf_tok = HFTokenizer(Unigram(_U_VOCAB, unk_id=0, byte_fallback=True))
    hf_tok.add_tokens([AddedToken("<s>", normalized=normalized, special=True, lstrip=lstrip, rstrip=rstrip)])
    hf_tok.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme=scheme, split=split)
    tok = Tokenizer(hf_tok)
    for text in _MATRIX_TEXTS:
        assert tok.encode(text).tolist() == hf_tok.encode(text).ids, (
            f"scheme={scheme} normalized={normalized} l/rstrip={lstrip},{rstrip} mismatch for {text!r}"
        )


def test_split_metaspace_accepted_when_provably_equal():
    """HF's split Metaspace cuts before every ▁; whole-string Viterbi is
    exactly equal iff every piece holds at most one ▁, leading (so no piece
    spans such a boundary) and "▁" itself is a piece."""
    hf_tok = HFTokenizer(Unigram(_U_VOCAB, unk_id=0, byte_fallback=True))
    hf_tok.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="always", split=True)
    tok = Tokenizer(hf_tok)
    for text in _MATRIX_TEXTS:
        assert tok.encode(text).tolist() == hf_tok.encode(text).ids, f"mismatch for {text!r}"


def test_split_metaspace_refused_when_pieces_cross_boundaries():
    """A "▁▁" piece can only match across a Metaspace split boundary, so
    whole-string Viterbi would diverge from HF — refuse at load time."""
    vocab = [*_U_VOCAB, ("▁▁", 2.0)]
    hf_tok = HFTokenizer(Unigram(vocab, unk_id=0, byte_fallback=True))
    hf_tok.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="always", split=True)
    with pytest.raises(RuntimeError, match="split"):
        Tokenizer(hf_tok)


def test_normalizer_sequence_parity():
    """Precompiled-free normalizer chains apply per chunk (strip, collapse,
    replace), like the SentencePiece backend's `apply_norm_ops`."""
    hf_tok = HFTokenizer(Unigram(_U_VOCAB, unk_id=0, byte_fallback=True))
    hf_tok.normalizer = normalizers.Sequence(
        [
            normalizers.Strip(left=True, right=True),
            normalizers.Replace(Regex(" {2,}"), " "),
        ]
    )
    hf_tok.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="always", split=False)
    tok = Tokenizer(hf_tok)
    for text in ["  Hi  Hi  ", "Hi   Hi", "Hi", " "]:
        assert tok.encode(text).tolist() == hf_tok.encode(text).ids, f"mismatch for {text!r}"


def test_no_byte_fallback_uses_unk():
    vocab = [("<unk>", 0.0), ("▁", -2.0), ("a", -3.0)]
    hf_tok = HFTokenizer(Unigram(vocab, unk_id=0, byte_fallback=False))
    hf_tok.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="never", split=False)
    tok = Tokenizer(hf_tok)
    assert tok.encode("a文").tolist() == hf_tok.encode("a文").ids == [2, 0]


# ---------------------------------------------------------------------------
# from_sentencepiece vs raw sentencepiece (golden IDs)
# ---------------------------------------------------------------------------

# SentencePieceProcessor.encode outputs for tests/fixtures/tiny_unigram.model
# (unigram, byte_fallback, nmt_nfkc + dummy prefix + whitespace collapsing),
# captured with sentencepiece 0.2.2.
TINY_UNIGRAM_GOLDEN = {
    'Hello, world!': [260, 397, 285, 321, 321, 262, 269, 274, 339],
    'double  space': [311, 262, 277, 278, 321, 285, 260, 299],
    ' leading': [313, 285, 264, 326, 268, 281, 270],
    'trailing ': [282, 266, 264, 268, 321, 268, 281, 270],
    '\ttab and\nnewline': [260, 316, 278, 305, 315, 285, 327, 321, 268, 281, 285],
    'CJK 日本語': [260, 352, 383, 357, 260, 334, 378, 335],
    'null\x00byte': [315, 277, 321, 321, 4, 278, 263, 323],
    'the quick brown fox': [307, 301, 277, 268, 308, 279, 266, 262, 327, 281, 271, 262, 291],
    'NFKC ﬁ ligature ½': [260, 359, 355, 357, 352, 271, 268, 313, 268, 270, 264, 267, 277, 266, 285, 260, 344, 230, 133, 136, 345],
    '': [],
    ' ': [],
    '日本語の テスト': [260, 334, 378, 335, 287, 260, 297, 296],
    'unseen 𠮷 char': [260, 324, 261, 285, 285, 281, 260, 244, 164, 178, 187, 260, 286, 399, 264, 266],
}


def test_from_sentencepiece_tiny_unigram():
    tok = Tokenizer.from_sentencepiece(FIXTURES / "tiny_unigram.model")
    for text, expected in TINY_UNIGRAM_GOLDEN.items():
        assert tok.encode(text).tolist() == expected, f"mismatch for {text!r}"


def test_model_path_routing():
    """A .model path passed to the Tokenizer constructor loads as sentencepiece."""
    direct = Tokenizer(FIXTURES / "tiny_unigram.model")
    explicit = Tokenizer.from_sentencepiece(FIXTURES / "tiny_unigram.model")
    for text in TINY_UNIGRAM_GOLDEN:
        assert direct.encode(text).tolist() == explicit.encode(text).tolist()


# ---------------------------------------------------------------------------
# Error paths
# ---------------------------------------------------------------------------


def test_missing_unk_id_errors():
    """Text no arc can cover, with unk_id absent: an error, not a panic."""
    hf_tok = HFTokenizer(Unigram([("a", 0.0), ("ab", 1.0)], unk_id=None, byte_fallback=False))
    tok = Tokenizer(hf_tok)
    with pytest.raises(Exception, match="unknown token"):
        tok.encode("abc")


def test_unsupported_wordpiece_still_refused():
    from tokenizers.models import WordPiece

    hf_tok = HFTokenizer(WordPiece({"[UNK]": 0, "hello": 1}, unk_token="[UNK]"))
    with pytest.raises(RuntimeError, match="Unsupported model type"):
        Tokenizer(hf_tok)
