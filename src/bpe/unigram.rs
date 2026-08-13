//! Unigram tokenization — SentencePiece-style score-based Viterbi
//! segmentation, mirroring HuggingFace `tokenizers`' Unigram model (its
//! `encode_optimized` DP, unknown-run fusing, and byte fallback) for
//! tokenizer.json files with `model.type: "Unigram"` — the LlamaTokenizer
//! unigram uploads such as sarashina.
//!
//! Encoding finds the segmentation maximizing the sum of per-piece log
//! scores over the Metaspace-transformed text, using the `min_score - 10`
//! penalty for unknown characters and fusing maximal unknown runs
//! (`fuse_unk`, the only mode HF's deserialized Unigram uses). With
//! `byte_fallback`, an unknown run's characters are emitted through the
//! `<0xHH>` vocab entries, one token per byte.
//!
//! The surrounding pipeline — tokenizer.json normalizer ops, the Metaspace
//! pre-tokenizer transform, and added (special) token splitting — is the
//! SentencePiece backend's, shared through the free functions in
//! [`super::sentencepiece`]. Unlike the BPE backends there is no merge
//! table; pieces carry the log scores that the Viterbi DP maximizes.

use crate::bpe::sentencepiece::{
    AddedTokenSpec, Metaspace, NormOp, PrependScheme, apply_metaspace_into, apply_norm_ops,
};
use crate::token::TokenId;
use eyre::{Result, ensure};
use rustc_hash::FxBuildHasher;
use std::collections::HashMap;
use std::sync::Arc;

/// SentencePiece's U+2581 word-initial marker.
const SP_MARK: &str = "\u{2581}";

/// The unknown-piece penalty sentencepiece and HF subtract from the worst
/// vocab score to rank unknown chars behind every known piece.
const UNK_PENALTY: f64 = 10.0;

/// A tokenizer mirroring HuggingFace's Unigram model with (optionally)
/// SentencePiece byte fallback. Holds the immutable model data; encoding
/// scratch lives in [`UnigramEncodeState`].
pub struct UnigramTokenizer {
    /// Piece strings by token id, as tokenizer.json's vocab lists them —
    /// byte-fallback entries keep their literal `<0xHH>` text (HF's Unigram
    /// vocabulary and trie treat them that way; the `<0xHH>` → byte
    /// conversion happens only when emitting a fallback and when decoding).
    /// Ids beyond the model vocab (added tokens) hold their content.
    pub(crate) pieces: Vec<Box<str>>,
    /// The pieces as raw bytes (byte entries converted), for `vocab`.
    pub(crate) vocab: Vec<Arc<[u8]>>,
    /// Piece string → token id, last duplicate winning like HF's
    /// `token_to_ids` map built by in-order insertion.
    pub(crate) token_to_ids: HashMap<Box<str>, TokenId, FxBuildHasher>,
    /// Per-id log score, aligned with `pieces` (model ids only).
    pub(crate) scores: Vec<f64>,
    /// Worst score in the vocab; the unknown-char arc scores
    /// `min_score - UNK_PENALTY` like HF (`min` over ALL entries, specials
    /// included).
    pub(crate) min_score: f64,
    pub(crate) unk_id: Option<TokenId>,
    pub(crate) byte_fallback: bool,
    /// Token id of each byte's `<0xHH>` entry (None when absent).
    pub(crate) byte_fallback_ids: [Option<TokenId>; 256],
    /// Charwise double-array Aho-Corasick over the piece strings: one
    /// overlapping scan reports every match (transitions step in whole
    /// UTF-8 code points, cheaper than bytewise on multibyte text), with
    /// byte offsets out. Match values are token ids (deduplicated last-wins
    /// at build).
    matcher: daachorse::charwise::CharwiseDoubleArrayAhoCorasick<u32>,
    /// Added tokens with `normalized: false`, matched in the raw input.
    pub(crate) added_tokens: Vec<AddedTokenSpec>,
    /// Added tokens with `normalized: true`, matched (with pre-normalized
    /// content) against normalizer output, before the Metaspace step.
    pub(crate) norm_added_tokens: Vec<AddedTokenSpec>,
    /// The tokenizer.json normalizer sequence, applied per chunk in order.
    pub(crate) norm_ops: Vec<NormOp>,
    /// The Metaspace pre-tokenizer, if the tokenizer.json has one.
    pub(crate) metaspace: Option<Metaspace>,
    /// Leftmost-longest automaton over `added_tokens` contents (pattern
    /// index == `added_tokens` index), like the SentencePiece path's.
    pub(crate) added_matcher: Option<aho_corasick::AhoCorasick>,
}

impl std::fmt::Debug for UnigramTokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "UnigramTokenizer {{ vocab_size: {}, byte_fallback: {} }}",
            self.pieces.len(),
            self.byte_fallback
        )
    }
}

/// Error type for the one failure encoding can hit: text that only unknown
/// arcs could cover, on a model without an `unk_id` (HF's
/// `UnigramError::MissingUnkId`).
fn missing_unk_err() -> eyre::Report {
    eyre::eyre!("Encountered an unknown token but `unk_id` is missing")
}

impl UnigramTokenizer {
    /// Assemble the model from parsed pieces/scores and pipeline parts
    /// (called by the tokenizer.json loader).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build(
        pieces: Vec<Box<str>>,
        scores: Vec<f64>,
        unk_id: Option<TokenId>,
        byte_fallback: bool,
        added_tokens: Vec<AddedTokenSpec>,
        norm_added_tokens: Vec<AddedTokenSpec>,
        norm_ops: Vec<NormOp>,
        metaspace: Option<Metaspace>,
    ) -> Result<Self> {
        if let Some(unk_id) = unk_id {
            ensure!(
                !pieces.is_empty(),
                "The vocabulary is empty but at least <unk> is needed"
            );
            ensure!(
                (unk_id.0 as usize) < pieces.len(),
                "The `unk_id` is larger than vocabulary size"
            );
        }
        if let Some(ms) = &metaspace
            && ms.split
        {
            // HF's Metaspace split cuts before EVERY ▁: pretokens are a
            // lone ▁ or "▁" + non-▁ chars. Treating it as no-split
            // (whole-string Viterbi) is exact exactly when no vocab piece
            // can span such a boundary — every piece must hold at most one
            // ▁, leading (pieces without ▁ or shaped "▁word"; a leading-run
            // piece like "▁▁" already diverges: split mode can never emit
            // it). "▁" itself must be a vocab piece too, so a ▁ position on
            // the DP path is always covered by a ▁-starting piece. Anything
            // else is refused rather than silently mistokenized.
            let has_sp = pieces.iter().any(|p| &**p == SP_MARK);
            let crosses = pieces.iter().any(|p| {
                // Any piece with more than a single leading ▁ (or a ▁ in any
                // other place) spans a Metaspace-split boundary.
                let marks = p.matches('\u{2581}').count();
                marks > 1 || (marks == 1 && !p.starts_with('\u{2581}'))
            });
            ensure!(
                has_sp && !crosses,
                "Metaspace pre_tokenizer with split is not supported for this Unigram \
                 model (vocab allows segments that cross or absorb ▁ boundaries)"
            );
        }

        // token_to_ids: in-order insertion, last duplicate wins (HF).
        let mut token_to_ids: HashMap<Box<str>, TokenId, FxBuildHasher> =
            HashMap::with_capacity_and_hasher(pieces.len(), FxBuildHasher);
        for (id, piece) in pieces.iter().enumerate() {
            token_to_ids.insert(piece.clone(), TokenId::from(id));
        }

        let mut min_score = f64::INFINITY;
        for &score in &scores {
            min_score = min_score.min(score);
        }

        // Matcher over the piece strings, deduplicated by content with the
        // token_to_ids id (last-wins) as the value. Empty pieces can sit in
        // `pieces`/token_to_ids (HF keeps them) but are no match candidates:
        // a zero-length arc would loop the DP.
        let mut uniq: HashMap<&str, u32, FxBuildHasher> =
            HashMap::with_capacity_and_hasher(pieces.len(), FxBuildHasher);
        for piece in &pieces {
            if !piece.is_empty() {
                uniq.insert(&**piece, token_to_ids[&**piece].0);
            }
        }
        let matcher = daachorse::charwise::CharwiseDoubleArrayAhoCorasick::with_values(uniq)
            .map_err(|e| eyre::eyre!("failed to build unigram matcher: {e}"))?;

        let mut byte_fallback_ids = [None; 256];
        if byte_fallback {
            for b in 0u16..=255 {
                let key: &str = &format!("<0x{b:02X}>");
                byte_fallback_ids[b as usize] =
                    token_to_ids.get(key).copied();
            }
            ensure!(
                byte_fallback_ids.iter().any(|id| id.is_some()),
                "byte_fallback is set but the vocab has no <0xHH> byte tokens"
            );
        }

        // The byte view of the vocab, for the `vocab` property: <0xHH>
        // entries convert to their byte, like the SentencePiece backend.
        let vocab: Vec<Arc<[u8]>> = pieces
            .iter()
            .map(|p| Arc::from(token_str_to_vocab_bytes(p).into_boxed_slice()))
            .collect();

        let added_matcher = (!added_tokens.is_empty()).then(|| {
            aho_corasick::AhoCorasick::builder()
                .match_kind(aho_corasick::MatchKind::LeftmostLongest)
                .kind(Some(aho_corasick::AhoCorasickKind::DFA))
                .build(added_tokens.iter().map(|t| t.content.as_bytes()))
                .expect("added-token automaton")
        });

        Ok(UnigramTokenizer {
            pieces,
            vocab,
            token_to_ids,
            scores,
            min_score,
            unk_id,
            byte_fallback,
            byte_fallback_ids,
            matcher,
            added_tokens,
            norm_added_tokens,
            norm_ops,
            metaspace,
            added_matcher,
        })
    }

    /// Extend the decode/vocab view with an added token living outside the
    /// model vocab (like the SentencePiece loader's
    /// `extend_vocab_with_added_tokens`): affects what ids decode to and
    /// what `vocab` reports, NOT the matcher/token_to_ids/scores the
    /// Viterbi sees, which stay the model's — HF's Unigram trie likewise
    /// only ever contains the model vocab.
    pub(crate) fn add_extra_vocab(&mut self, id: u32, content: &str) {
        let id = id as usize;
        if id >= self.pieces.len() {
            self.pieces.resize(id + 1, "".into());
            self.vocab.resize(id + 1, Arc::from(Vec::new().as_slice()));
        }
        if self.pieces[id].is_empty() && !content.is_empty() {
            self.pieces[id] = content.into();
            self.vocab[id] = Arc::from(content.as_bytes());
        }
    }

    /// Create an encoder with its own scratch space.
    pub fn encoder(&self) -> UnigramEncoder<'_> {
        UnigramEncoder {
            model: self,
            state: UnigramEncodeState::new(),
        }
    }

    /// Convenience: encode a single text (creates a temporary encoder).
    pub fn encode_raw(&self, input: &str) -> Result<Vec<TokenId>> {
        let mut out = Vec::new();
        let mut state = UnigramEncodeState::new();
        self.encode_raw_cb(&mut state, input, &mut |tokens: &[TokenId]| {
            out.extend_from_slice(tokens)
        })?;
        Ok(out)
    }

    /// Encode into a token buffer; see [`Self::encode_raw_cb`].
    pub fn encode_raw_with(
        &self,
        state: &mut UnigramEncodeState,
        input: &str,
        out: &mut Vec<TokenId>,
    ) -> Result<()> {
        self.encode_raw_cb(state, input, &mut |tokens: &[TokenId]| {
            out.extend_from_slice(tokens)
        })
    }

    /// Encode raw (un-normalized) text with added-token splitting: the
    /// raw-matched (`normalized: false`) tokens cut the input into chunks,
    /// each chunk sees the normalizer ops, the normalized-matched tokens,
    /// and Metaspace + Viterbi — the SentencePiece backend's section flow
    /// (without its split-document positions: Unigram encoding has no
    /// proven-safe in-document cut points, so `first` is enough).
    pub fn encode_raw_cb<F: FnMut(&[TokenId])>(
        &self,
        state: &mut UnigramEncodeState,
        input: &str,
        f: &mut F,
    ) -> Result<()> {
        let Some(matcher) = &self.added_matcher else {
            return self.encode_section_cb(state, input, true, f);
        };
        let mut chunk_start = 0usize;
        let mut first = true;
        for m in matcher.find_iter(input.as_bytes()) {
            let spec = &self.added_tokens[m.pattern().as_usize()];
            if m.start() < chunk_start {
                // Swallowed by the previous match's rstrip.
                continue;
            }
            let mut chunk = &input[chunk_start..m.start()];
            if spec.lstrip {
                chunk = chunk.trim_end();
            }
            if !chunk.is_empty() {
                self.encode_section_cb(state, chunk, first, f)?;
            }
            f(&[spec.id]);
            chunk_start = m.end();
            if spec.rstrip {
                chunk_start += input[chunk_start..].len() - input[chunk_start..].trim_start().len();
            }
            first = false;
        }
        let chunk = &input[chunk_start..];
        if !chunk.is_empty() {
            self.encode_section_cb(state, chunk, first, f)?;
        }
        Ok(())
    }

    /// Encode one raw section: normalizer ops → normalized added-token
    /// splitting → Metaspace → Viterbi. HF does not re-normalize the parts
    /// around a normalized added-token match.
    fn encode_section_cb<F: FnMut(&[TokenId])>(
        &self,
        state: &mut UnigramEncodeState,
        text: &str,
        first_section: bool,
        f: &mut F,
    ) -> Result<()> {
        let normed = apply_norm_ops(&self.norm_ops, text);

        if self.norm_added_tokens.is_empty() {
            // Metaspace writes into the state's reusable scratch, not a
            // per-chunk allocation.
            let mut buf = std::mem::take(&mut state.norm_buf);
            let final_text = apply_metaspace_into(&self.metaspace, &normed, first_section, &mut buf);
            let result = self.encode_normalized_cb(state, final_text, f);
            state.norm_buf = buf;
            return result;
        }

        let mut remaining: &str = &normed;
        let mut first = first_section;
        while !remaining.is_empty() {
            match find_added_token(&self.norm_added_tokens, remaining) {
                Some((pos, spec)) => {
                    let part = if spec.lstrip {
                        remaining[..pos].trim_end()
                    } else {
                        &remaining[..pos]
                    };
                    if !part.is_empty() {
                        let mut buf = std::mem::take(&mut state.norm_buf);
                        let final_text = apply_metaspace_into(&self.metaspace, part, first, &mut buf);
                        let result = self.encode_normalized_cb(state, final_text, f);
                        state.norm_buf = buf;
                        result?;
                    }
                    f(&[spec.id]);
                    let mut rest = &remaining[pos + spec.content.len()..];
                    if spec.rstrip {
                        rest = rest.trim_start();
                    }
                    remaining = rest;
                    first = false;
                }
                None => {
                    let mut buf = std::mem::take(&mut state.norm_buf);
                    let final_text = apply_metaspace_into(&self.metaspace, remaining, first, &mut buf);
                    let result = self.encode_normalized_cb(state, final_text, f);
                    state.norm_buf = buf;
                    result?;
                    break;
                }
            }
        }
        Ok(())
    }

    /// Encode Metaspace/normalizer-processed text: the Viterbi DP of HF's
    /// `Unigram::encode_optimized` plus its `tokenize`'s unknown-run →
    /// byte-fallback/unk mapping. `f` receives token runs.
    pub fn encode_normalized_cb<F: FnMut(&[TokenId])>(
        &self,
        state: &mut UnigramEncodeState,
        input: &str,
        f: &mut F,
    ) -> Result<()> {
        if input.is_empty() {
            return Ok(());
        }
        let bytes = input.as_bytes();
        let size = bytes.len();
        state.begin(size);

        // Match collection: one overlapping scan of the whole text into ONE
        // flat arena, hung as per-position singly-linked chains off `heads`
        // (no per-position Vec headers; the whole frontier is one linear
        // write). Positions getting ≥1 hit are recorded in `touched` and
        // only those heads are cleared afterwards. Chain order is provably
        // irrelevant (no two distinct pieces share (start, end)).
        let mut heads = std::mem::take(&mut state.heads);
        let mut arena = std::mem::take(&mut state.arena);
        let mut touched = std::mem::take(&mut state.touched);
        if heads.len() < size + 1 {
            heads.resize(size + 1, NO_CAND);
        }
        arena.clear();
        for m in self.matcher.find_overlapping_iter(input) {
            let start = m.start();
            if heads[start] == NO_CAND {
                touched.push(start as u32);
            }
            arena.push(Cand {
                len: (m.end() - start) as u32,
                id: m.value(),
                next: heads[start],
            });
            heads[start] = arena.len() as u32 - 1;
        }

        let unk_score = self.min_score - UNK_PENALTY;
        let scores = &self.scores;
        let mut starts_at = 0usize;
        while starts_at < size {
            let till = state.score_of(starts_at);
            let mblen = UTF8_LEN[bytes[starts_at] as usize] as usize;
            let mut has_single_node = false;
            let mut c = heads[starts_at];
            while c != NO_CAND {
                let cand = &arena[c as usize];
                state.update(
                    starts_at + cand.len as usize,
                    scores[cand.id as usize] + till,
                    starts_at,
                    cand.id,
                );
                has_single_node |= cand.len as usize == mblen;
                c = cand.next;
            }
            if !has_single_node {
                let Some(unk_id) = self.unk_id else {
                    for &p in &touched {
                        heads[p as usize] = NO_CAND;
                    }
                    touched.clear();
                    state.touched = touched;
                    state.arena = arena;
                    state.heads = heads;
                    return Err(missing_unk_err());
                };
                state.update(starts_at + mblen, unk_score + till, starts_at, unk_id.0);
            }
            starts_at += mblen;
        }

        // Heads reset to empty only where a candidate landed.
        for &p in &touched {
            heads[p as usize] = NO_CAND;
        }
        touched.clear();
        state.touched = touched;
        state.arena = arena;
        state.heads = heads;

        // Backtrack into spans (id, start, end), fused-unk runs extended
        // backwards to one span — HF pushes each unk node's string onto a
        // reversed buffer and concats, which is the same span.
        let mut ends_at = size;
        while ends_at > 0 {
            // Unwritten here means unreachable — only possible without unk
            // arcs, which already errored above.
            if !state.written(ends_at) {
                return Err(missing_unk_err());
            }
            let from = state.nodes[ends_at].from as usize;
            let id = state.nodes[ends_at].id;
            match (self.unk_id, state.spans.last_mut()) {
                (Some(unk), Some((span_id, span_start, _)))
                    if id == unk.0 && *span_id == unk.0 && *span_start == ends_at as u32 =>
                {
                    *span_start = from as u32;
                }
                _ => state.spans.push((id, from as u32, ends_at as u32)),
            }
            ends_at = from;
        }
        // Emit in text order (spans were built backwards).
        let unk = self.unk_id.map(|u| u.0);
        let mut out = std::mem::take(&mut state.out_tokens);
        out.clear();
        for &(id, start, end) in state.spans.iter().rev() {
            if Some(id) != unk {
                out.push(TokenId(id));
                continue;
            }
            // Unknown run: HF looks the fused string up first (it can't be
            // a real piece — the DP would have matched it), then falls back
            // to its bytes or the unk id.
            let text = &input[start as usize..end as usize];
            if let Some(&found) = self.token_to_ids.get(text) {
                out.push(found);
                continue;
            }
            let byte_ids = if self.byte_fallback {
                let mut ids = Vec::with_capacity(text.len());
                let mut all_present = true;
                for &b in text.as_bytes() {
                    match self.byte_fallback_ids[b as usize] {
                        Some(byte_id) => ids.push(byte_id),
                        None => {
                            all_present = false;
                            break;
                        }
                    }
                }
                if all_present { Some(ids) } else { None }
            } else {
                None
            };
            match byte_ids {
                Some(ids) => out.extend_from_slice(&ids),
                None => out.push(self.unk_id.ok_or_else(missing_unk_err)?),
            }
        }
        state.out_tokens = out;
        f(&state.out_tokens);
        Ok(())
    }

    /// Whether encoding puts a ▁ in front of ordinary text — decode then
    /// strips the resulting leading space, like the SentencePiece backend.
    fn prepends_space(&self) -> bool {
        self.metaspace
            .as_ref()
            .is_some_and(|ms| ms.prepend != PrependScheme::Never)
            || self
                .norm_ops
                .iter()
                .any(|op| matches!(op, NormOp::Prepend(_)))
    }

    /// Decode token IDs to bytes, mirroring the json decoder chain these
    /// models ship (`Replace ▁→" "` on each piece → `ByteFallback` →
    /// `Fuse`): a maximal run of `<0xHH>` tokens becomes its raw bytes,
    /// valid UTF-8 decoded as-is, invalid replaced with one U+FFFD per byte
    /// token, like HF's ByteFallback decoder.
    pub fn decode(&self, tokens: &[TokenId]) -> Vec<u8> {
        let mut out = String::new();
        let mut byte_run: Vec<u8> = Vec::new();
        let flush = |out: &mut String, byte_run: &mut Vec<u8>| {
            if byte_run.is_empty() {
                return;
            }
            match String::from_utf8(std::mem::take(byte_run)) {
                Ok(s) => out.push_str(&s),
                Err(e) => {
                    for _ in 0..e.into_bytes().len() {
                        out.push('\u{FFFD}');
                    }
                }
            }
        };
        for &t in tokens {
            let idx: usize = t.into();
            if idx >= self.pieces.len() {
                continue;
            }
            let piece: &str = &self.pieces[idx];
            if let Some(b) = parse_byte_piece(piece) {
                byte_run.push(b);
            } else {
                flush(&mut out, &mut byte_run);
                out.push_str(&piece.replace(SP_MARK, " "));
            }
        }
        flush(&mut out, &mut byte_run);
        let mut bytes = out.into_bytes();
        if self.prepends_space() && bytes.first() == Some(&b' ') {
            bytes.remove(0);
        }
        bytes
    }

    /// Size of the vocabulary: one greater than the largest token ID,
    /// including added tokens.
    pub fn vocab_size(&self) -> usize {
        self.pieces.len()
    }

    /// Vocabulary entries as `(id, bytes)` pairs in ID order, including
    /// added tokens and skipping IDs with no assigned content.
    pub fn vocab_entries(&self) -> impl Iterator<Item = (u32, &[u8])> {
        super::vocab_entries(&self.vocab)
    }
}

/// `<0xHH>` piece → its byte, using HF's uppercase spelling
/// (lowercase hex too, like the byte-level loader's parser).
fn parse_byte_piece(s: &str) -> Option<u8> {
    if s.len() == 6 && s.starts_with("<0x") && s.ends_with('>') {
        u8::from_str_radix(&s[3..5], 16).ok()
    } else {
        None
    }
}

/// Vocab string → the bytes the `vocab` property reports: `<0xHH>` entries
/// as their byte, everything else as its UTF-8 (▁ kept as-is), matching the
/// SentencePiece backend's table.
fn token_str_to_vocab_bytes(s: &str) -> Vec<u8> {
    match parse_byte_piece(s) {
        Some(byte) => vec![byte],
        None => s.as_bytes().to_vec(),
    }
}

/// Leftmost match of any spec's content in `text`; ties go to the longest
/// content, like HF's aho-corasick LeftmostLongest added-token matching.
/// (Same helper as the SentencePiece path's, kept local for the
/// norm-added-token section loop.)
fn find_added_token<'s>(
    specs: &'s [AddedTokenSpec],
    text: &str,
) -> Option<(usize, &'s AddedTokenSpec)> {
    let mut best: Option<(usize, &AddedTokenSpec)> = None;
    for spec in specs {
        if let Some(pos) = text.find(spec.content.as_str()) {
            let better = match best {
                None => true,
                Some((best_pos, best_spec)) => {
                    pos < best_pos
                        || (pos == best_pos && spec.content.len() > best_spec.content.len())
                }
            };
            if better {
                best = Some((pos, spec));
            }
        }
    }
    best
}


/// UTF-8 character byte length from the lead byte — positions stepped here
/// are always char boundaries, so the continuation-byte case (1) is
/// unreachable in practice.
const UTF8_LEN: [u32; 256] = {
    let mut t = [1u32; 256];
    let mut b = 0xC0;
    loop {
        if b > 0xDF {
            break;
        }
        t[b] = 2;
        b += 1;
    }
    let mut b = 0xE0;
    loop {
        if b > 0xEF {
            break;
        }
        t[b] = 3;
        b += 1;
    }
    let mut b = 0xF0;
    loop {
        if b > 0xFF {
            break;
        }
        t[b] = 4;
        b += 1;
    }
    t
};

/// One packed Viterbi node record: DP candidates touch a node's score,
/// from, and id on every update, so keeping them in one cacheline (vs 4
/// separate array lanes) turns 4 scattered loads into 1.
#[derive(Clone, Copy)]
struct DpNode {
    score: f64,
    from: u32,
    id: u32,
    /// Stamp of the encode the record belongs to; current iff == cur_epoch.
    epoch: u32,
}

/// Per-thread scratch for the Viterbi DP: the node array is "cleared" for
/// a fresh encode by bumping a generation stamp (`begin`), not by writing
/// to it; the match buckets keep their capacity across encodes. There is
/// no unit cache — Unigram's absolute score accumulation makes ties
/// context-sensitive, so cached substring results could flip tie breaks.
/// Per-thread scratch for the Viterbi DP: the DP node array is "cleared"
/// per encode by bumping a generation stamp (`begin`); match candidates
/// live in ONE flat arena, with per-position chains hung off `heads`
/// (singly-linked, newest first — order provably irrelevant: two distinct
/// pieces can never share (start, end)). There is no unit cache —
/// Unigram's absolute score accumulation makes ties context-sensitive, so
/// cached substring results could flip tie breaks.
pub struct UnigramEncodeState {
    /// Per byte-start first-candidate index into `arena`, or NO_CAND.
    heads: Vec<u32>,
    /// Flat candidate storage, one entry per matcher hit.
    arena: Vec<Cand>,
    /// Positions that received ≥1 candidate in the current encode (only
    /// those heads get cleared afterwards; the head array is otherwise
    /// treated as empty-by-invariant).
    touched: Vec<u32>,
    /// DP nodes indexed by byte position (see [`DpNode`]).
    nodes: Vec<DpNode>,
    cur_epoch: u32,
    /// Reusable buffer for the normalized/Metaspace-transformed chunk.
    norm_buf: String,
    /// Reusable assembled output run handed to the emit callback.
    out_tokens: Vec<TokenId>,
    /// Backtracked (id, start, end) spans, built in reverse text order.
    spans: Vec<(u32, u32, u32)>,
}

/// One match candidate in the arena: the piece's byte length and token id,
/// linked from the position's chain head.
#[derive(Clone, Copy)]
struct Cand {
    len: u32,
    id: u32,
    next: u32, // next in chain, or NO_CAND
}

const NO_CAND: u32 = u32::MAX;

impl UnigramEncodeState {
    pub fn new() -> Self {
        UnigramEncodeState {
            heads: Vec::new(),
            arena: Vec::new(),
            touched: Vec::new(),
            nodes: Vec::new(),
            cur_epoch: 0,
            norm_buf: String::new(),
            out_tokens: Vec::new(),
            spans: Vec::new(),
        }
    }

    /// Size the node array for `size` text bytes and open a fresh
    /// generation: no writes to the untouched entries is the point.
    fn begin(&mut self, size: usize) {
        if self.nodes.len() < size + 1 {
            self.nodes.resize(
                size + 1,
                DpNode {
                    score: 0.0,
                    from: 0,
                    id: 0,
                    epoch: 0,
                },
            );
        }
        self.cur_epoch = self.cur_epoch.wrapping_add(1);
        if self.cur_epoch == 0 {
            // Generation wrap (2^32 encodes on one state): rebase everything.
            for n in &mut self.nodes {
                n.epoch = 0;
            }
            self.cur_epoch = 1;
        }
        self.spans.clear();
    }

    /// The node's best-path score if written this generation, else the HF
    /// default 0.0.
    #[inline(always)]
    fn score_of(&self, pos: usize) -> f64 {
        let n = &self.nodes[pos];
        if n.epoch == self.cur_epoch { n.score } else { 0.0 }
    }

    /// HF's `starts_at.is_none() || candidate > best` node update.
    #[inline(always)]
    fn update(&mut self, pos: usize, score: f64, from: usize, id: u32) {
        let n = &mut self.nodes[pos];
        if n.epoch != self.cur_epoch || score > n.score {
            n.epoch = self.cur_epoch;
            n.score = score;
            n.from = from as u32;
            n.id = id;
        }
    }

    /// Whether the node was written this generation (backtracking guard).
    #[inline(always)]
    fn written(&self, pos: usize) -> bool {
        self.nodes[pos].epoch == self.cur_epoch
    }
}

/// An encoder holding a model reference plus its own scratch. Create one
/// per thread for parallel encoding.
pub struct UnigramEncoder<'a> {
    model: &'a UnigramTokenizer,
    state: UnigramEncodeState,
}

impl<'a> UnigramEncoder<'a> {
    /// Encode raw (un-normalized) text with added-token splitting.
    pub fn encode_raw(&mut self, input: &str) -> Result<Vec<TokenId>> {
        let mut out = Vec::new();
        self.model.encode_raw_with(&mut self.state, input, &mut out)?;
        Ok(out)
    }

    /// Like [`Self::encode_raw`], emitting token runs through `f`.
    pub fn encode_raw_cb<F: FnMut(&[TokenId])>(
        &mut self,
        input: &str,
        f: &mut F,
    ) -> Result<()> {
        self.model.encode_raw_cb(&mut self.state, input, f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model(pieces: &[(&str, f64)], unk: Option<u32>, bf: bool) -> UnigramTokenizer {
        UnigramTokenizer::build(
            pieces.iter().map(|p| p.0.into()).collect(),
            pieces.iter().map(|p| p.1).collect(),
            unk.map(TokenId::from),
            bf,
            vec![],
            vec![],
            vec![],
            None,
        )
        .unwrap()
    }

    fn encode(m: &UnigramTokenizer, text: &str) -> Vec<u32> {
        m.encode_raw(text).unwrap().into_iter().map(u32::from).collect()
    }

    fn tids(ids: &[u32]) -> Vec<TokenId> {
        ids.iter().map(|&i| TokenId::from(i)).collect()
    }

    /// HF's own Unigram doc example (models/unigram/model.rs `encode`):
    /// "abcdacdxx" → ["abcd", "a", "cd", "xx"], "xx" a fused unknown → unk.
    #[test]
    fn test_hf_doc_example() {
        let m = model(
            &[
                ("<unk>", 0.0),
                ("a", 0.0),
                ("b", 0.0),
                ("c", 0.0),
                ("d", 0.0),
                ("cd", 1.0),
                ("ab", 2.0),
                ("abc", 5.0),
                ("abcd", 10.0),
            ],
            Some(0),
            false,
        );
        assert_eq!(encode(&m, "abcdacdxx"), [8, 1, 5, 0]);
    }

    /// HF's test_encode2 expectations (optimized path, fuse_unk = true);
    /// ids per the piece list below ("d" and "x" have no piece → unk).
    #[test]
    fn test_hf_encode2() {
        let m = model(
            &[
                ("<unk>", 0.0),
                ("ab", 0.0),
                ("cd", -0.1),
                ("abc", -0.2),
                ("a", -0.3),
                ("b", -0.4),
                ("c", -0.5),
                ("ABC", -0.5),
                ("abcdabcd", 20.0),
                ("q", 20.5),
                ("r", 20.5),
                ("qr", -0.5),
            ],
            Some(0),
            false,
        );
        assert_eq!(encode(&m, "abc"), [3]);
        assert_eq!(encode(&m, "AB"), [0]); // fused unknown
        assert_eq!(encode(&m, "abcd"), [1, 2]);
        assert_eq!(encode(&m, "abcc"), [3, 6]);
        assert_eq!(encode(&m, "xabcabaabcdd"), [0, 3, 1, 4, 1, 2, 0]);
        assert_eq!(encode(&m, "xyz東京"), [0]); // one fused unknown
        assert_eq!(encode(&m, "ABC"), [7]);
        assert_eq!(encode(&m, "abABCcd"), [1, 7, 2]);
        assert_eq!(encode(&m, "ababcdabcdcd"), [1, 8, 2]);
        assert_eq!(encode(&m, "abqrcd"), [1, 9, 10, 2]);
    }

    /// HF's test_unigram_bytefallback: unknown fused chars decompose into
    /// the byte entries; a byte entry missing from the vocab means the
    /// whole fused run is unk.
    #[test]
    fn test_byte_fallback() {
        let m = model(
            &[("<unk>", 0.0), ("<0xC3>", -0.01), ("<0xA9>", -0.03)],
            Some(0),
            true,
        );
        assert_eq!(encode(&m, "é"), [1, 2]);
        // "?é" fuses; <0x3F> for "?" is missing → the whole run is unk.
        assert_eq!(encode(&m, "?é"), [0]);
        assert_eq!(encode(&m, "?"), [0]);
    }

    #[test]
    fn test_decode_byte_runs() {
        let m = model(
            &[
                ("<unk>", 0.0),
                ("<0xE5>", -0.01),
                ("<0x8F>", -0.02),
                ("<0xAB>", -0.03),
                ("▁", -0.04),
                ("a", -0.05),
            ],
            Some(0),
            false,
        );
        // 叫 via a byte run; per-byte replacement chars on invalid runs (HF
        // ByteFallback decoder); ▁ → " " via the Replace decoder.
        assert_eq!(m.decode(&tids(&[1, 2, 3])), "叫".as_bytes().to_vec());
        assert_eq!(m.decode(&tids(&[1, 2])), "\u{FFFD}\u{FFFD}".as_bytes().to_vec());
        assert_eq!(m.decode(&tids(&[4, 5])), b" a".to_vec());
    }

    /// Added tokens cut the input into chunks (matched atomically), and
    /// ids beyond the model vocab decode via `add_extra_vocab`.
    #[test]
    fn test_added_token_splitting() {
        let added = vec![AddedTokenSpec {
            content: "<s>".to_string(),
            id: TokenId::from(9),
            lstrip: false,
            rstrip: false,
        }];
        let mut m = UnigramTokenizer::build(
            ["<unk>", "a", "bc", "▁"].iter().map(|p| (*p).into()).collect(),
            vec![0.0, -0.1, -0.2, -0.3],
            Some(TokenId::from(0)),
            false,
            added,
            vec![],
            vec![],
            Some(Metaspace { prepend: PrependScheme::Never, split: false }),
        )
        .unwrap();
        m.add_extra_vocab(9, "<s>");
        assert_eq!(encode(&m, "a<s>bc"), [1, 9, 2]);
        assert_eq!(m.vocab_size(), 10);
        assert_eq!(m.decode(&tids(&[9])), b"<s>".to_vec());
    }

    /// Without an unk_id, text only unknown arcs could cover fails like
    /// HF's MissingUnkId instead of panicking.
    #[test]
    fn test_missing_unk_errors() {
        let m = model(&[("a", 0.0), ("ab", 1.0)], None, false);
        assert!(m.encode_raw("abc").is_err());
    }
}
