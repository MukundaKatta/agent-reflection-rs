/*!
`agent-reflection` is a tiny, dependency-free building block for a
self-evaluation / reflection loop over LLM agent outputs.

An agent produces an output, critiques it, assigns a quality score in
`[0.0, 1.0]`, and optionally proposes an improvement. [`ReflectionStore`]
records those reflections across turns so the loop can decide when an output
is "good enough", surface the best candidate, or retry the failing ones.

# Example

```rust
use agent_reflection::ReflectionStore;

let mut store = ReflectionStore::new();

// Record a few self-evaluations from successive agent turns.
store.record("first draft", "too vague", 0.4);
store.record_with_suggestion(
    "second draft",
    "much clearer, minor nits",
    0.85,
    "tighten the closing sentence",
);

// Inspect the loop's progress.
assert_eq!(store.len(), 2);
assert_eq!(store.passing(0.7).len(), 1);

let best = store.best().unwrap();
assert_eq!(best.output, "second draft");
assert!(best.passes(0.7));
```
*/

#![forbid(unsafe_code)]

/// A single reflection entry: an agent output paired with its self-evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct ReflectionResult {
    /// Stable index of this entry within its [`ReflectionStore`].
    pub id: usize,
    /// The original output being evaluated.
    pub output: String,
    /// The critique / self-evaluation text.
    pub critique: String,
    /// Quality score, expected to be in `[0.0, 1.0]`.
    pub score: f64,
    /// Suggested improvement, if any.
    pub suggestion: Option<String>,
}

impl ReflectionResult {
    /// Returns `true` when the score meets or exceeds `threshold`.
    ///
    /// A `NaN` score never passes any threshold.
    ///
    /// ```
    /// # use agent_reflection::ReflectionResult;
    /// let r = ReflectionResult {
    ///     id: 0,
    ///     output: "x".into(),
    ///     critique: "ok".into(),
    ///     score: 0.8,
    ///     suggestion: None,
    /// };
    /// assert!(r.passes(0.7));
    /// assert!(!r.passes(0.9));
    /// ```
    pub fn passes(&self, threshold: f64) -> bool {
        self.score >= threshold
    }
}

/// Stores [`ReflectionResult`] entries accumulated across agent turns.
#[derive(Debug, Default, Clone)]
pub struct ReflectionStore {
    entries: Vec<ReflectionResult>,
}

impl ReflectionStore {
    /// Creates an empty store.
    pub fn new() -> Self {
        Self::default()
    }

    /// Records a reflection and returns its id.
    ///
    /// The `score` is clamped into `[0.0, 1.0]`; a `NaN` score is stored as
    /// `0.0` so that downstream comparisons stay well defined.
    pub fn record(&mut self, output: &str, critique: &str, score: f64) -> usize {
        let id = self.entries.len();
        self.entries.push(ReflectionResult {
            id,
            output: output.to_string(),
            critique: critique.to_string(),
            score: normalize_score(score),
            suggestion: None,
        });
        id
    }

    /// Records a reflection together with a suggested improvement.
    ///
    /// Like [`record`](Self::record), the score is normalized into `[0.0, 1.0]`.
    pub fn record_with_suggestion(
        &mut self,
        output: &str,
        critique: &str,
        score: f64,
        suggestion: &str,
    ) -> usize {
        let id = self.record(output, critique, score);
        self.entries[id].suggestion = Some(suggestion.to_string());
        id
    }

    /// Returns the entry with the given id, if it exists.
    pub fn get(&self, id: usize) -> Option<&ReflectionResult> {
        self.entries.get(id)
    }

    /// Returns the number of stored entries.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no entries are stored.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns all stored entries in insertion order.
    pub fn all(&self) -> &[ReflectionResult] {
        &self.entries
    }

    /// Iterates over all stored entries in insertion order.
    pub fn iter(&self) -> std::slice::Iter<'_, ReflectionResult> {
        self.entries.iter()
    }

    /// Average score across all entries, or `None` when the store is empty.
    pub fn avg_score(&self) -> Option<f64> {
        if self.entries.is_empty() {
            return None;
        }
        Some(self.entries.iter().map(|e| e.score).sum::<f64>() / self.entries.len() as f64)
    }

    /// Entries whose score meets or exceeds `threshold`.
    pub fn passing(&self, threshold: f64) -> Vec<&ReflectionResult> {
        self.entries
            .iter()
            .filter(|e| e.passes(threshold))
            .collect()
    }

    /// Entries whose score is below `threshold`.
    pub fn failing(&self, threshold: f64) -> Vec<&ReflectionResult> {
        self.entries
            .iter()
            .filter(|e| !e.passes(threshold))
            .collect()
    }

    /// Highest-scoring entry, or `None` when the store is empty.
    ///
    /// Scores are normalized on insertion, so this never panics on `NaN`.
    pub fn best(&self) -> Option<&ReflectionResult> {
        self.entries
            .iter()
            .max_by(|a, b| a.score.total_cmp(&b.score))
    }

    /// Lowest-scoring entry, or `None` when the store is empty.
    pub fn worst(&self) -> Option<&ReflectionResult> {
        self.entries
            .iter()
            .min_by(|a, b| a.score.total_cmp(&b.score))
    }

    /// Removes all stored entries.
    pub fn clear(&mut self) {
        self.entries.clear();
    }
}

impl<'a> IntoIterator for &'a ReflectionStore {
    type Item = &'a ReflectionResult;
    type IntoIter = std::slice::Iter<'a, ReflectionResult>;

    fn into_iter(self) -> Self::IntoIter {
        self.entries.iter()
    }
}

/// Clamps a score into `[0.0, 1.0]`, mapping `NaN` to `0.0`.
fn normalize_score(score: f64) -> f64 {
    if score.is_nan() {
        0.0
    } else {
        score.clamp(0.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn record_and_get() {
        let mut s = ReflectionStore::new();
        let id = s.record("output", "good", 0.8);
        let r = s.get(id).unwrap();
        assert_eq!(r.output, "output");
        assert!((r.score - 0.8).abs() < 1e-9);
    }

    #[test]
    fn passes_threshold() {
        let r = ReflectionResult {
            id: 0,
            output: "x".into(),
            critique: "ok".into(),
            score: 0.75,
            suggestion: None,
        };
        assert!(r.passes(0.7));
        assert!(!r.passes(0.8));
    }

    #[test]
    fn avg_score() {
        let mut s = ReflectionStore::new();
        s.record("a", "ok", 0.6);
        s.record("b", "ok", 0.8);
        let avg = s.avg_score().unwrap();
        assert!((avg - 0.7).abs() < 1e-9);
    }

    #[test]
    fn avg_score_empty() {
        let s = ReflectionStore::new();
        assert!(s.avg_score().is_none());
    }

    #[test]
    fn passing_and_failing() {
        let mut s = ReflectionStore::new();
        s.record("a", "bad", 0.4);
        s.record("b", "ok", 0.9);
        s.record("c", "meh", 0.7);
        assert_eq!(s.passing(0.7).len(), 2);
        assert_eq!(s.failing(0.7).len(), 1);
    }

    #[test]
    fn best() {
        let mut s = ReflectionStore::new();
        s.record("a", "c", 0.5);
        s.record("b", "c", 0.9);
        s.record("c", "c", 0.7);
        assert!((s.best().unwrap().score - 0.9).abs() < 1e-9);
    }

    #[test]
    fn worst() {
        let mut s = ReflectionStore::new();
        s.record("a", "c", 0.5);
        s.record("b", "c", 0.9);
        s.record("c", "c", 0.2);
        assert!((s.worst().unwrap().score - 0.2).abs() < 1e-9);
    }

    #[test]
    fn best_and_worst_empty() {
        let s = ReflectionStore::new();
        assert!(s.best().is_none());
        assert!(s.worst().is_none());
    }

    #[test]
    fn record_with_suggestion() {
        let mut s = ReflectionStore::new();
        let id = s.record_with_suggestion("out", "bad", 0.3, "try being more concise");
        assert_eq!(
            s.get(id).unwrap().suggestion.as_deref(),
            Some("try being more concise")
        );
    }

    #[test]
    fn len_and_empty() {
        let mut s = ReflectionStore::new();
        assert!(s.is_empty());
        s.record("x", "y", 0.5);
        assert_eq!(s.len(), 1);
    }

    #[test]
    fn clear() {
        let mut s = ReflectionStore::new();
        s.record("x", "y", 0.5);
        s.clear();
        assert!(s.is_empty());
    }

    #[test]
    fn ids_sequential() {
        let mut s = ReflectionStore::new();
        let a = s.record("x", "y", 0.5);
        let b = s.record("p", "q", 0.6);
        assert_eq!(a, 0);
        assert_eq!(b, 1);
    }

    #[test]
    fn missing_id_returns_none() {
        let s = ReflectionStore::new();
        assert!(s.get(99).is_none());
    }

    #[test]
    fn no_suggestion_is_none() {
        let mut s = ReflectionStore::new();
        let id = s.record("x", "y", 0.5);
        assert!(s.get(id).unwrap().suggestion.is_none());
    }

    #[test]
    fn passing_all() {
        let mut s = ReflectionStore::new();
        s.record("a", "c", 1.0);
        s.record("b", "c", 1.0);
        assert_eq!(s.passing(0.9).len(), 2);
    }

    #[test]
    fn scores_are_clamped() {
        let mut s = ReflectionStore::new();
        let hi = s.record("a", "over", 1.5);
        let lo = s.record("b", "under", -0.3);
        assert!((s.get(hi).unwrap().score - 1.0).abs() < 1e-9);
        assert!((s.get(lo).unwrap().score - 0.0).abs() < 1e-9);
    }

    #[test]
    fn nan_score_is_normalized_and_best_does_not_panic() {
        let mut s = ReflectionStore::new();
        s.record("a", "ok", 0.6);
        // A NaN score would previously panic in `best()` via partial_cmp().unwrap().
        s.record("b", "broken", f64::NAN);
        let nan_entry = s.get(1).unwrap();
        assert!((nan_entry.score - 0.0).abs() < 1e-9);
        // best() must still return the real maximum without panicking.
        assert!((s.best().unwrap().score - 0.6).abs() < 1e-9);
        assert!((s.worst().unwrap().score - 0.0).abs() < 1e-9);
    }

    #[test]
    fn nan_score_never_passes() {
        let mut s = ReflectionStore::new();
        s.record("a", "broken", f64::NAN);
        // Normalized to 0.0, so it fails any positive threshold.
        assert_eq!(s.passing(0.1).len(), 0);
        assert_eq!(s.failing(0.1).len(), 1);
    }

    #[test]
    fn iter_and_all_match_insertion_order() {
        let mut s = ReflectionStore::new();
        s.record("a", "c", 0.1);
        s.record("b", "c", 0.2);
        let via_all: Vec<&str> = s.all().iter().map(|e| e.output.as_str()).collect();
        let via_iter: Vec<&str> = s.iter().map(|e| e.output.as_str()).collect();
        let via_into: Vec<&str> = (&s).into_iter().map(|e| e.output.as_str()).collect();
        assert_eq!(via_all, vec!["a", "b"]);
        assert_eq!(via_iter, vec!["a", "b"]);
        assert_eq!(via_into, vec!["a", "b"]);
    }
}
