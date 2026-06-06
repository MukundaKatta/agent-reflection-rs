# agent-reflection

A small, dependency-free Rust library providing a self-evaluation and reflection
loop for LLM agent outputs. It lets you record critiques of agent-generated
output, attach quality scores and improvement suggestions, and query that history
across turns to decide whether an output is good enough or should be retried.

## What it does

The crate centers on two types:

- **`ReflectionResult`** — a single reflection entry. It holds the original
  `output`, the `critique` (self-evaluation text), a quality `score` in the range
  `[0.0, 1.0]`, and an optional `suggestion` for improvement. Use
  `ReflectionResult::passes(threshold)` to check whether an entry meets a quality
  bar.

- **`ReflectionStore`** — an in-memory store of reflections across turns. Record
  entries, then aggregate and filter them to drive an agent's
  generate → critique → revise loop.

### `ReflectionStore` API

| Method | Description |
| --- | --- |
| `new()` / `Default` | Create an empty store. |
| `record(output, critique, score)` | Record a reflection; returns its `id`. |
| `record_with_suggestion(output, critique, score, suggestion)` | Record a reflection with an improvement suggestion. |
| `get(id)` | Look up a reflection by id. |
| `len()` / `is_empty()` | Size of the store. |
| `avg_score()` | Average score across all entries (`None` if empty). |
| `passing(threshold)` | Entries with `score >= threshold`. |
| `failing(threshold)` | Entries below `threshold`. |
| `best()` | Highest-scoring entry. |
| `clear()` | Remove all entries. |

## Installation

Add the crate to your `Cargo.toml`:

```toml
[dependencies]
agent-reflection = "0.1"
```

Or from a Git checkout:

```toml
[dependencies]
agent-reflection = { git = "https://github.com/MukundaKatta/agent-reflection-rs" }
```

## Usage

```rust
use agent_reflection::ReflectionStore;

let mut store = ReflectionStore::new();

// Record a critique of an agent output with a quality score.
let id = store.record("original output", "my critique", 0.7);

let r = store.get(id).unwrap();
assert!((r.score - 0.7).abs() < 1e-9);
assert!(r.passes(0.7));

// Record a weaker output along with a concrete suggestion to improve it.
store.record_with_suggestion("draft answer", "too verbose", 0.4, "be more concise");

// Drive a retry loop: keep revising until something passes the bar.
if store.passing(0.7).is_empty() {
    // ... regenerate and re-record ...
}

// Inspect aggregate quality.
if let Some(avg) = store.avg_score() {
    println!("average score: {avg:.2}");
}

// Pick the best candidate produced so far.
if let Some(best) = store.best() {
    println!("best output: {}", best.output);
}
```

## Tech stack

- **Language:** Rust (edition 2021)
- **Dependencies:** none (standard library only)
- **License:** MIT

## Development

```bash
cargo build      # compile the library
cargo test       # run the unit test suite
cargo clippy     # lint
```

## License

Licensed under the [MIT License](https://opensource.org/licenses/MIT).
