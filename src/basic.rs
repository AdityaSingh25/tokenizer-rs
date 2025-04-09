use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

type Id = u32;
const VERSION: &str = "minbpe-v1";
const BASE_VOCAB: usize = 256;

#[derive(thiserror::Error, Debug)]
pub enum TokenizerError {
    #[error("vocab_size must be >= {0}")]
    SmallVocab(usize),
    #[error("invalid id: {0}")]
    InvalidId(Id),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("serde error: {0}")]
    Serde(#[from] serde_json::Error),
    #[error("utf8 decode failed")]
    Utf8,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ModelFile {
    version: String,
    // rank encodes merge priority: lower = earlier (better) merge
    rank: Vec<((Id, Id), Id)>,
    vocab: Vec<Vec<u8>>,
}

#[derive(Debug, Clone)]
pub struct BasicTokenizer {
    /// rank[(a,b)] = new_id with implied priority = position in training
    rank: HashMap<(Id, Id), (Id, u32)>, // maps pair -> (merged_id, priority)
    /// id -> token bytes; dense for fast decode
    vocab: Vec<Vec<u8>>,
}

impl Default for BasicTokenizer {
    fn default() -> Self {
        Self::new()
    }
}

impl BasicTokenizer {
    /// Create a byte-level BPE tokenizer with base vocab 0..=255.
    pub fn new() -> Self {
        let mut vocab = Vec::with_capacity(BASE_VOCAB);
        for i in 0..BASE_VOCAB {
            vocab.push(vec![i as u8]);
        }
        BasicTokenizer {
            rank: HashMap::new(),
            vocab,
        }
    }

    /// Train from raw text to reach `vocab_size` (>=256). Deterministic & early-exit if no merges remain.
    ///
    /// # Example
    /// ```
    /// # use your_crate::BasicTokenizer;
    /// let mut tok = BasicTokenizer::new();
    /// tok.train("banana bandana", 270).unwrap();
    /// let ids = tok.encode("banana").unwrap();
    /// let text = tok.decode(&ids).unwrap();
    /// assert_eq!(text, "banana");
    /// ```
    pub fn train(&mut self, text: &str, vocab_size: usize) -> Result<(), TokenizerError> {
        if vocab_size < BASE_VOCAB {
            return Err(TokenizerError::SmallVocab(BASE_VOCAB));
        }
        // Initialize ids from bytes
        let mut ids: Vec<Id> = text.bytes().map(|b| b as Id).collect();
        let mut priority: u32 = 0;

        while self.vocab.len() < vocab_size {
            let stats = get_stats(&ids);
            if stats.is_empty() {
                break; // nothing to merge
            }

            let ((a, b), _count) = stats
                .into_iter()
                .collect::<Vec<((Id, Id), usize)>>()
                .into_iter()
                .max_by(|(p1, c1), (p2, c2)| {
                    use std::cmp::Ordering::*;
                    match c1.cmp(c2) {
                        Less => Less,
                        Greater => Greater,
                        Equal => p1.cmp(p2), // stable tie-break on pair value
                    }
                })
                .unwrap();

            let new_id: Id = self.vocab.len() as Id;
            // merge stream
            ids = merge_stream(&ids, (a, b), new_id);

            // record rank with priority
            self.rank.insert((a, b), (new_id, priority));
            priority = priority.saturating_add(1);

            // build new token bytes = token[a] + token[b]
            let new_bytes = {
                let t1 = self
                    .vocab
                    .get(a as usize)
                    .ok_or(TokenizerError::InvalidId(a))?;
                let t2 = self
                    .vocab
                    .get(b as usize)
                    .ok_or(TokenizerError::InvalidId(b))?;
                let mut out = Vec::with_capacity(t1.len() + t2.len());
                out.extend_from_slice(t1);
                out.extend_from_slice(t2);
                out
            };
            self.vocab.push(new_bytes);
        }
        Ok(())
    }

    pub fn encode(&self, text: &str) -> Result<Vec<Id>, TokenizerError> {
        let mut ids: Vec<Id> = text.bytes().map(|b| b as Id).collect();

        let prio = |pair: (Id, Id)| -> Option<(Id, u32)> { self.rank.get(&pair).copied() };

        loop {
            if ids.len() < 2 {
                break;
            }
            // Scan current stream’s pairs and pick the available pair with min priority.
            let mut best: Option<((Id, Id), (Id, u32))> = None;
            for w in ids.windows(2) {
                let pair = (w[0], w[1]);
                if let Some(info) = prio(pair) {
                    best = match best {
                        None => Some((pair, info)),
                        Some((_p, cur)) if info.1 < cur.1 => Some((pair, info)), // lower priority is better
                        Some(other) => Some(other),
                    }
                }
            }
            if let Some((pair, (merged_id, _priority))) = best {
                ids = merge_stream(&ids, pair, merged_id);
            } else {
                break; // no applicable merges known
            }
        }
        Ok(ids)
    }

    pub fn decode(&self, ids: &[Id]) -> Result<String, TokenizerError> {
        let mut bytes = Vec::new();
        for &id in ids {
            let tok = self
                .vocab
                .get(id as usize)
                .ok_or(TokenizerError::InvalidId(id))?;
            bytes.extend_from_slice(tok);
        }
        String::from_utf8(bytes).map_err(|_| TokenizerError::Utf8)
    }

    pub fn save<P: AsRef<Path>>(&self, path: P) -> Result<(), TokenizerError> {
        let mut rank_pairs: Vec<((Id, Id), Id)> = Vec::with_capacity(self.rank.len());
        let mut tmp: Vec<((Id, Id), (Id, u32))> = self.rank.iter().map(|(k, v)| (*k, *v)).collect();
        tmp.sort_by_key(|(_, (_merged, prio))| *prio);
        for (pair, (merged, _prio)) in tmp {
            rank_pairs.push((pair, merged));
        }
        let model = ModelFile {
            version: VERSION.to_string(),
            rank: rank_pairs,
            vocab: self.vocab.clone(),
        };
        let mut w = BufWriter::new(File::create(path)?);
        serde_json::to_writer_pretty(&mut w, &model)?;
        w.flush()?;
        Ok(())
    }

    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, TokenizerError> {
        let mut r = BufReader::new(File::open(path)?);
        let mut s = String::new();
        r.read_to_string(&mut s)?;
        let model: ModelFile = serde_json::from_str(&s)?;
        if model.version != VERSION {}
        let mut rank = HashMap::with_capacity(model.rank.len());
        for (prio, (pair, merged)) in model.rank.iter().enumerate() {
            rank.insert(*pair, (*merged, prio as u32));
        }
        Ok(BasicTokenizer {
            rank,
            vocab: model.vocab,
        })
    }

    /// Current vocabulary size.
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Returns the raw bytes for an id.
    pub fn token_bytes(&self, id: Id) -> Option<&[u8]> {
        self.vocab.get(id as usize).map(|v| v.as_slice())
    }
}

fn get_stats(ids: &[Id]) -> BTreeMap<(Id, Id), usize> {
    // BTreeMap for deterministic ordering if counts tie (helps reproducibility)
    let mut stats: BTreeMap<(Id, Id), usize> = BTreeMap::new();
    for w in ids.windows(2) {
        let pair = (w[0], w[1]);
        *stats.entry(pair).or_insert(0) += 1;
    }
    stats
}

fn merge_stream(ids: &[Id], pair: (Id, Id), new_id: Id) -> Vec<Id> {
    let mut out = Vec::with_capacity(ids.len());
    let mut i = 0;
    while i + 1 < ids.len() {
        if ids[i] == pair.0 && ids[i + 1] == pair.1 {
            out.push(new_id);
            i += 2;
        } else {
            out.push(ids[i]);
            i += 1;
        }
    }
    if i < ids.len() {
        out.push(ids[i]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_basic() {
        let mut t = BasicTokenizer::new();
        t.train("banana bandana", 270).unwrap();
        let text = "bandana banana";
        let ids = t.encode(text).unwrap();
        let out = t.decode(&ids).unwrap();
        assert_eq!(out, text);
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn roundtrip_basic() {
            let mut t = BasicTokenizer::new();
            t.train("banana bandana", 270).unwrap();
            let text = "bandana banana";
            let ids = t.encode(text).unwrap();
            let out = t.decode(&ids).unwrap();
            assert_eq!(out, text);
        }

        #[test]
        fn deterministic_training() {
            use super::*;

            let mut a = BasicTokenizer::new();
            let mut b = BasicTokenizer::new();
            let data = "abracadabra abracadabra";

            a.train(data, 270).unwrap();
            b.train(data, 270).unwrap();

            let mut rank_a: Vec<(u32, (Id, Id), Id)> = a
                .rank
                .iter()
                .map(|(&(p0, p1), &(merged, prio))| (prio, (p0, p1), merged))
                .collect();
            rank_a.sort_by(|x, y| x.0.cmp(&y.0).then_with(|| x.1.cmp(&y.1)));

            let mut rank_b: Vec<(u32, (Id, Id), Id)> = b
                .rank
                .iter()
                .map(|(&(p0, p1), &(merged, prio))| (prio, (p0, p1), merged))
                .collect();
            rank_b.sort_by(|x, y| x.0.cmp(&y.0).then_with(|| x.1.cmp(&y.1)));

            assert_eq!(rank_a, rank_b, "rank order/content must be identical");
            assert_eq!(a.vocab, b.vocab, "vocab must be identical");
        }

        #[test]
        fn save_load() {
            let mut t = BasicTokenizer::new();
            t.train("hello hello hello", 265).unwrap();
            let ids = t.encode("hello").unwrap();
            let path = std::env::temp_dir().join("bpe_model.json");
            t.save(&path).unwrap();
            let loaded = BasicTokenizer::load(&path).unwrap();
            assert_eq!(loaded.decode(&ids).unwrap(), "hello");
        }

        #[test]
        fn handles_small_text() {
            let mut t = BasicTokenizer::new();
            t.train("a", 300).unwrap();
            let ids = t.encode("a").unwrap();
            assert_eq!(t.decode(&ids).unwrap(), "a");
        }
    }
}
