//! Transcript-based duplicate detection for ingested videos.
//!
//! Two videos with different YouTube IDs (and often edited titles) are
//! treated as duplicates when most 6-word sequences in one transcript also
//! appear in the other:
//! - cross-channel or same-channel re-uploads (~70%+ overlap in both
//!   directions), and
//! - standalone Shorts/clips carved out of a longer kept video (~70%+ of the
//!   clip's 6-word shingles appear in the full video).

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

/// Number of consecutive normalized words in each comparison shingle.
pub const SHINGLE_WORDS: usize = 6;

/// Minimum unique shingles a transcript must have before it can match or be
/// matched as a duplicate, preventing accidental collisions on tiny texts.
pub const MIN_SHINGLES: usize = 20;

/// Share of the candidate video's unique 6-word shingles that must appear in
/// another kept transcript to classify it as a duplicate.
pub const DUPLICATE_CONTAINMENT_THRESHOLD: f64 = 0.70;

/// Maximum Unicode character length stored in `insights.excluded_reason` /
/// `insights.info_reason`.
const MAX_REASON_CHARS: usize = 300;

const FNV_OFFSET_BASIS: u64 = 0xcbf29ce484222325;
const FNV_PRIME: u64 = 0x100000001b3;

/// Subset of a kept video's stored record needed for duplicate checks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredKeptTranscript {
    pub video_id: String,
    pub title: String,
    pub published_at: String,
    pub text: String,
}

/// A matched duplicate relationship pointing to the canonical kept video.
#[derive(Debug, Clone, PartialEq)]
pub struct DuplicateMatch {
    pub original_video_id: String,
    pub original_title: String,
    pub overlap_ratio: f64,
    pub original_word_count: usize,
    pub candidate_word_count: usize,
}

impl DuplicateMatch {
    /// Reason stored when a candidate video is skipped as a duplicate of an
    /// existing kept video.
    pub fn reason(&self) -> String {
        self.format_reason("Duplicate of")
    }

    /// Reason stored when an existing shorter clip is superseded by a newly
    /// ingested full video.
    pub fn clip_reason(&self) -> String {
        self.format_reason("Duplicate clip of")
    }

    fn format_reason(&self, prefix: &str) -> String {
        let pct = (self.overlap_ratio * 100.0).round().clamp(0.0, 100.0) as u32;
        let raw = format!(
            "{} {}: {} ({}% match)",
            prefix,
            self.original_video_id.trim(),
            self.original_title.trim(),
            pct
        );
        raw.trim().chars().take(MAX_REASON_CHARS).collect()
    }
}

/// Streams normalized 6-word FNV-1a shingle hashes for `text` and returns the
/// total normalized word count. Words are delimited by non-alphanumeric
/// characters and lowercased per Unicode scalar value.
fn for_each_shingle(text: &str, mut f: impl FnMut(u64)) -> usize {
    let mut window = [0u64; SHINGLE_WORDS];
    let mut word_count = 0usize;
    let mut word_hash = FNV_OFFSET_BASIS;
    let mut in_word = false;

    let mut push_word = |wh: u64| {
        window[word_count % SHINGLE_WORDS] = wh;
        word_count += 1;
        if word_count >= SHINGLE_WORDS {
            let mut sh = FNV_OFFSET_BASIS;
            let start = word_count % SHINGLE_WORDS;
            for k in 0..SHINGLE_WORDS {
                let h = window[(start + k) % SHINGLE_WORDS];
                for byte in h.to_le_bytes() {
                    sh ^= u64::from(byte);
                    sh = sh.wrapping_mul(FNV_PRIME);
                }
            }
            f(sh);
        }
    };

    for ch in text.chars() {
        if ch.is_alphanumeric() {
            in_word = true;
            if ch == 'ß' || ch == 'ẞ' {
                for &b in b"ss" {
                    word_hash ^= u64::from(b);
                    word_hash = word_hash.wrapping_mul(FNV_PRIME);
                }
            } else {
                for lc in ch.to_lowercase() {
                    let mut buf = [0u8; 4];
                    let bytes = lc.encode_utf8(&mut buf).as_bytes();
                    for &b in bytes {
                        word_hash ^= u64::from(b);
                        word_hash = word_hash.wrapping_mul(FNV_PRIME);
                    }
                }
            }
        } else if in_word {
            push_word(word_hash);
            word_hash = FNV_OFFSET_BASIS;
            in_word = false;
        }
    }
    if in_word {
        push_word(word_hash);
    }

    word_count
}

/// Builds the set of unique 6-word shingle hashes and total word count for
/// `text`.
pub fn shingle_set(text: &str) -> (HashSet<u64>, usize) {
    let mut set = HashSet::new();
    let words = for_each_shingle(text, |h| {
        set.insert(h);
    });
    (set, words)
}

/// Computes what fraction of `candidate_set` appears in `existing_text`,
/// returning `(containment_ratio, existing_word_count)`.
///
/// Only hashes already present in `candidate_set` are inserted into the match
/// accumulator, so non-matching transcripts allocate no extra hash entries.
pub fn containment_against_set(candidate_set: &HashSet<u64>, existing_text: &str) -> (f64, usize) {
    if candidate_set.len() < MIN_SHINGLES {
        return (0.0, 0);
    }
    let mut matched = HashSet::new();
    let existing_words = for_each_shingle(existing_text, |h| {
        if candidate_set.contains(&h) {
            matched.insert(h);
        }
    });
    (matched.len() as f64 / candidate_set.len() as f64, existing_words)
}

/// Finds the best existing kept video that already covers `candidate_text` at
/// or above `DUPLICATE_CONTAINMENT_THRESHOLD`.
pub fn find_best_match(
    candidate_text: &str,
    existing_kept: &[StoredKeptTranscript],
) -> Option<DuplicateMatch> {
    let (candidate_set, candidate_word_count) = shingle_set(candidate_text);
    if candidate_set.len() < MIN_SHINGLES {
        return None;
    }

    let mut best: Option<(f64, usize, &StoredKeptTranscript)> = None;
    for item in existing_kept {
        let (cont, orig_words) = containment_against_set(&candidate_set, &item.text);
        if cont < DUPLICATE_CONTAINMENT_THRESHOLD {
            continue;
        }
        let replace = match &best {
            None => true,
            Some((best_cont, best_words, best_item)) => {
                if (cont - *best_cont).abs() > 1e-9 {
                    cont > *best_cont
                } else if orig_words != *best_words {
                    orig_words > *best_words
                } else {
                    compare_date_and_id(
                        &item.published_at,
                        &item.video_id,
                        &best_item.published_at,
                        &best_item.video_id,
                    ) == Ordering::Less
                }
            }
        };
        if replace {
            best = Some((cont, orig_words, item));
        }
    }

    best.map(|(overlap_ratio, original_word_count, item)| DuplicateMatch {
        original_video_id: item.video_id.clone(),
        original_title: item.title.clone(),
        overlap_ratio,
        original_word_count,
        candidate_word_count,
    })
}

/// Finds existing kept videos that are substantially shorter clips covered by
/// the newly kept `full_text` (e.g. a Short processed before its full episode).
pub fn find_subsumed_clips(
    full_video_id: &str,
    full_title: &str,
    full_text: &str,
    existing_kept: &[StoredKeptTranscript],
) -> Vec<(String, DuplicateMatch)> {
    let (full_set, full_words) = shingle_set(full_text);
    if full_set.len() < MIN_SHINGLES {
        return Vec::new();
    }

    let mut subsumed = Vec::new();
    for item in existing_kept {
        if item.video_id == full_video_id {
            continue;
        }
        // Fast byte-length prefilter: the full video must be noticeably longer
        // than the clip, so near-equal re-uploads never supersede earlier work.
        if item.text.len().saturating_mul(3) >= full_text.len().saturating_mul(2) {
            // Byte length can differ for Unicode punctuation, so also verify
            // via shingle counts when texts are close in bytes only if needed;
            // however any >=1.5x shingle count difference in English/mixed
            // transcripts also has comfortably smaller byte length.
            continue;
        }
        let (item_set, item_words) = shingle_set(&item.text);
        if item_set.len() < MIN_SHINGLES || full_set.len().saturating_mul(2) <= item_set.len().saturating_mul(3) {
            continue;
        }
        let shared = item_set.iter().filter(|h| full_set.contains(h)).count();
        let cont = shared as f64 / item_set.len() as f64;
        if cont >= DUPLICATE_CONTAINMENT_THRESHOLD {
            subsumed.push((
                item.video_id.clone(),
                DuplicateMatch {
                    original_video_id: full_video_id.to_string(),
                    original_title: full_title.to_string(),
                    overlap_ratio: cont,
                    original_word_count: full_words,
                    candidate_word_count: item_words,
                },
            ));
        }
    }
    subsumed
}

fn compare_date_and_id(pub_a: &str, id_a: &str, pub_b: &str, id_b: &str) -> Ordering {
    let ta = pub_a.trim();
    let tb = pub_b.trim();
    (ta.is_empty(), ta, id_a).cmp(&(tb.is_empty(), tb, id_b))
}

/// Decides which of two mutually overlapping transcripts is the canonical
/// copy (`Ordering::Less` means `a` is preferred over `b`).
fn prefer_left_over_right(
    words_a: usize,
    pub_a: &str,
    id_a: &str,
    words_b: usize,
    pub_b: &str,
    id_b: &str,
) -> bool {
    if words_a.saturating_mul(10) >= words_b.saturating_mul(11) {
        return true;
    }
    if words_b.saturating_mul(10) >= words_a.saturating_mul(11) {
        return false;
    }
    compare_date_and_id(pub_a, id_a, pub_b, id_b) == Ordering::Less
}

/// Scans an entire collection of already-kept transcripts and returns the
/// duplicate entries to disqualify as `(duplicate_video_id, match_against_canonical)`.
///
/// For any group of duplicates, preserves one canonical video (strictly longer
/// transcript by >=10% words, or earliest `published_at` when lengths are close).
pub fn find_existing_duplicates(videos: &[StoredKeptTranscript]) -> Vec<(String, DuplicateMatch)> {
    let n = videos.len();
    if n < 2 {
        return Vec::new();
    }

    let prepared: Vec<(HashSet<u64>, usize)> = videos.iter().map(|v| shingle_set(&v.text)).collect();

    // Build phase-invariant inverted index over sampled shingles.
    let mut index: HashMap<u64, Vec<usize>> = HashMap::new();
    for (idx, (shingles, _)) in prepared.iter().enumerate() {
        if shingles.len() < MIN_SHINGLES {
            continue;
        }
        let sample_all = shingles.len() < 120;
        for &h in shingles {
            if sample_all || (h & 3) == 0 {
                index.entry(h).or_default().push(idx);
            }
        }
    }

    // Count shared sampled shingles per unordered pair (i < j).
    let mut pair_hits: HashMap<(usize, usize), usize> = HashMap::new();
    for bucket in index.values() {
        if bucket.len() < 2 || bucket.len() > 40 {
            continue;
        }
        for a_pos in 0..bucket.len() {
            for b_pos in (a_pos + 1)..bucket.len() {
                let i = bucket[a_pos];
                let j = bucket[b_pos];
                let key = if i < j { (i, j) } else { (j, i) };
                *pair_hits.entry(key).or_insert(0) += 1;
            }
        }
    }

    // Exact containment evaluation for candidate pairs; record directed beats:
    // (winner_idx, loser_idx, ratio_of_loser_in_winner).
    let mut best_beat: Vec<Option<(usize, f64)>> = vec![None; n];
    for ((i, j), hits) in pair_hits {
        if hits < 2 {
            continue;
        }
        let (ref si, wi) = prepared[i];
        let (ref sj, wj) = prepared[j];
        let (smaller, larger) = if si.len() <= sj.len() { (si, sj) } else { (sj, si) };
        let shared = smaller.iter().filter(|h| larger.contains(h)).count();
        let ci = shared as f64 / si.len() as f64;
        let cj = shared as f64 / sj.len() as f64;

        let i_in_j = ci >= DUPLICATE_CONTAINMENT_THRESHOLD;
        let j_in_i = cj >= DUPLICATE_CONTAINMENT_THRESHOLD;
        if !i_in_j && !j_in_i {
            continue;
        }

        let (winner, loser, ratio) = if i_in_j && !j_in_i {
            (j, i, ci)
        } else if j_in_i && !i_in_j {
            (i, j, cj)
        } else if prefer_left_over_right(
            wi,
            &videos[i].published_at,
            &videos[i].video_id,
            wj,
            &videos[j].published_at,
            &videos[j].video_id,
        ) {
            (i, j, cj)
        } else {
            (j, i, ci)
        };

        let replace = match best_beat[loser] {
            None => true,
            Some((cur_w, cur_r)) => {
                if (ratio - cur_r).abs() > 1e-9 {
                    ratio > cur_r
                } else {
                    prefer_left_over_right(
                        prepared[winner].1,
                        &videos[winner].published_at,
                        &videos[winner].video_id,
                        prepared[cur_w].1,
                        &videos[cur_w].published_at,
                        &videos[cur_w].video_id,
                    )
                }
            }
        };
        if replace {
            best_beat[loser] = Some((winner, ratio));
        }
    }

    // Resolve chains to canonical roots (guarding against hypothetical cycles).
    let mut results: Vec<(String, DuplicateMatch)> = Vec::new();
    for loser in 0..n {
        let Some((mut cur_winner, mut ratio)) = best_beat[loser] else {
            continue;
        };
        let mut visited = vec![loser, cur_winner];
        while let Some((next_winner, next_ratio)) = best_beat[cur_winner] {
            if visited.contains(&next_winner) {
                // Break rare non-transitive length/date cycles deterministically:
                // keep the node in the cycle with the most words, then earliest date.
                let mut best_node = cur_winner;
                for &node in &visited {
                    if prefer_left_over_right(
                        prepared[node].1,
                        &videos[node].published_at,
                        &videos[node].video_id,
                        prepared[best_node].1,
                        &videos[best_node].published_at,
                        &videos[best_node].video_id,
                    ) {
                        best_node = node;
                    }
                }
                cur_winner = best_node;
                break;
            }
            visited.push(next_winner);
            cur_winner = next_winner;
            ratio = ratio.min(next_ratio);
        }
        if cur_winner == loser {
            continue;
        }
        // Recompute exact containment against the resolved canonical root when available.
        let (ref sl, wl) = prepared[loser];
        let (ref sw, ww) = prepared[cur_winner];
        if !sl.is_empty() {
            let shared = sl.iter().filter(|h| sw.contains(h)).count();
            let direct_ratio = shared as f64 / sl.len() as f64;
            if direct_ratio >= DUPLICATE_CONTAINMENT_THRESHOLD {
                ratio = direct_ratio;
            }
        }
        results.push((
            videos[loser].video_id.clone(),
            DuplicateMatch {
                original_video_id: videos[cur_winner].video_id.clone(),
                original_title: videos[cur_winner].title.clone(),
                overlap_ratio: ratio,
                original_word_count: ww,
                candidate_word_count: wl,
            },
        ));
    }

    results.sort_by(|a, b| {
        a.1.original_video_id
            .cmp(&b.1.original_video_id)
            .then_with(|| a.0.cmp(&b.0))
    });
    results
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kept(id: &str, title: &str, pub_at: &str, text: &str) -> StoredKeptTranscript {
        StoredKeptTranscript {
            video_id: id.to_string(),
            title: title.to_string(),
            published_at: pub_at.to_string(),
            text: text.to_string(),
        }
    }

    fn base_lecture_words() -> Vec<&'static str> {
        vec![
            "modern", "compilers", "transform", "high", "level", "source", "code", "into",
            "efficient", "machine", "instructions", "through", "multiple", "intermediate", "passes",
            "starting", "with", "lexical", "analysis", "and", "recursive", "descent", "parsing",
            "before", "lowering", "syntax", "trees", "into", "static", "single", "assignment",
            "form", "where", "register", "allocation", "graph", "coloring", "assigns", "virtual",
            "temporaries", "onto", "limited", "physical", "processor", "registers", "without",
            "unnecessary", "memory", "spills", "during", "tight", "inner", "loops",
        ]
    }

    #[test]
    fn exact_identical_transcripts_match_with_ratio_one() {
        let text = base_lecture_words().join(" ");
        let existing = vec![kept("vid_orig", "Compiler Design Deep Dive", "2026-11-01", &text)];

        let m = find_best_match(&text, &existing).expect("should detect exact duplicate");
        assert_eq!(m.original_video_id, "vid_orig");
        assert!((m.overlap_ratio - 1.0).abs() < 1e-9, "got {}", m.overlap_ratio);
        assert!(m.reason().contains("Duplicate of vid_orig: Compiler Design Deep Dive (100% match)"));
    }

    #[test]
    fn reupload_with_minor_edits_and_different_title_still_matches() {
        let orig_words = base_lecture_words();
        let orig_text = orig_words.join(" ");

        // Swap out the final 4 words out of 53 (~15% shingles altered, leaving >80% containment).
        let mut edited = orig_words.clone();
        let len = edited.len();
        edited[len - 1] = "cycles";
        edited[len - 2] = "critical";
        edited[len - 3] = "very";
        let edited_text = edited.join(" ");

        let existing = vec![kept("vid_a", "Original Upload Title", "2026-11-01", &orig_text)];
        let m = find_best_match(&edited_text, &existing).expect("re-upload should match");
        assert_eq!(m.original_video_id, "vid_a");
        assert!(m.overlap_ratio >= DUPLICATE_CONTAINMENT_THRESHOLD);
    }

    #[test]
    fn unicode_and_german_umlauts_are_tokenized_and_matched() {
        let text = "Künstliche Intelligenz verändert Softwareentwicklung grundlegend über große Sprachmodelle \
                    mit präziser Speicherverwaltung für zuverlässige Produktivsysteme im täglichen Einsatz \
                    durch strukturierte Überprüfung aller Schnittstellen und außergewöhnlich schnelle Auswertung \
                    ohne unnötige Verzögerung bei großen Datenmengen";
        let upper = text.to_uppercase();
        let existing = vec![kept("vid_de", "KI Systeme", "2026-11-05", text)];

        let m = find_best_match(&upper, &existing).expect("unicode text should match case-insensitively");
        assert_eq!(m.original_video_id, "vid_de");
        assert!((m.overlap_ratio - 1.0).abs() < 1e-9);
    }

    #[test]
    fn clip_matches_full_video_but_full_video_does_not_match_clip() {
        let mut full_words = base_lecture_words();
        let extra = [
            "furthermore", "vectorized", "execution", "engines", "process", "columnar", "batches",
            "across", "cache", "lines", "minimizing", "branch", "mispredictions", "while",
            "prefetching", "upcoming", "tuples", "from", "contiguous", "buffers", "directly",
            "into", "wide", "simd", "lanes", "for", "sustained", "analytical", "throughput",
            "across", "billions", "of", "rows", "per", "second", "on", "commodity", "hardware",
            "servers", "without", "lock", "contention", "or", "excessive", "garbage", "collection",
        ];
        full_words.extend_from_slice(&extra);
        let clip_text = base_lecture_words()[..28].join(" ");
        let full_text = full_words.join(" ");

        // Clip arriving after full video -> rejected immediately as duplicate.
        let m = find_best_match(&clip_text, &[kept("full1", "Full Episode", "2026-11-01", &full_text)])
            .expect("clip should match full episode");
        assert_eq!(m.original_video_id, "full1");
        assert!(m.overlap_ratio >= 0.99);

        // Full video arriving after clip -> NOT rejected as duplicate of clip.
        let existing_clip = vec![kept("clip1", "Short Clip", "2026-11-01", &clip_text)];
        assert!(find_best_match(&full_text, &existing_clip).is_none());

        // And full video supersedes the shorter clip.
        let subsumed = find_subsumed_clips("full1", "Full Episode", &full_text, &existing_clip);
        assert_eq!(subsumed.len(), 1);
        assert_eq!(subsumed[0].0, "clip1");
        assert_eq!(subsumed[0].1.original_video_id, "full1");
        assert!(subsumed[0].1.clip_reason().starts_with("Duplicate clip of full1:"));
    }

    #[test]
    fn identical_titles_with_different_transcripts_are_not_duplicates() {
        let text_a = base_lecture_words().join(" ");
        let text_b = "Quantum error correction relies on surface codes that distribute logical qubits \
                      across noisy physical lattices while stabilizer measurements detect bit flips and \
                      phase errors before fault tolerant gates propagate corruption throughout cryogenic \
                      microwave control electronics and superconducting resonator arrays";
        let existing = vec![kept("vid_1", "Weekly AI Roundup", "2026-11-01", &text_a)];
        assert!(find_best_match(text_b, &existing).is_none());
    }

    #[test]
    fn tiny_texts_below_min_shingles_never_match() {
        let short = "hello world this has only ten words in total";
        let existing = vec![kept("vid_short", "Tiny Video", "2026-11-01", short)];
        assert!(find_best_match(short, &existing).is_none());
    }

    #[test]
    fn find_existing_duplicates_picks_one_canonical_for_three_way_group() {
        let mut full_words = base_lecture_words();
        full_words.extend_from_slice(&[
            "additionally", "link", "time", "optimization", "merges", "compilation", "units",
            "for", "whole", "program", "inlining", "across", "module", "boundaries", "eliminating",
            "redundant", "indirect", "calls", "and", "dead", "branches", "throughout", "libraries",
            "written", "by", "different", "teams",
        ]);
        let full_text = full_words.join(" ");
        let reup_text = full_text.clone();
        let clip_text = base_lecture_words()[..30].join(" ");

        let videos = vec![
            kept("c_clip", "Short Clip", "2026-11-01", &clip_text),
            kept("b_reup", "Later Reupload", "2026-11-10", &reup_text),
            kept("a_orig", "Canonical Full Episode", "2026-11-05", &full_text),
        ];

        let dups = find_existing_duplicates(&videos);
        assert_eq!(dups.len(), 2, "expected 2 duplicates, got {:?}", dups);
        let dup_ids: Vec<&str> = dups.iter().map(|(id, _)| id.as_str()).collect();
        assert!(dup_ids.contains(&"b_reup"));
        assert!(dup_ids.contains(&"c_clip"));
        for (_, m) in &dups {
            assert_eq!(m.original_video_id, "a_orig");
        }
    }

    #[test]
    fn reason_truncates_to_max_reason_chars_cleanly() {
        let long_title = "Ä".repeat(400);
        let m = DuplicateMatch {
            original_video_id: "UC123456789".to_string(),
            original_title: long_title,
            overlap_ratio: 0.996,
            original_word_count: 1000,
            candidate_word_count: 1000,
        };
        let r = m.reason();
        assert_eq!(r.chars().count(), MAX_REASON_CHARS);
        assert!(r.starts_with("Duplicate of UC123456789:"));
    }
}
