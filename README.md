# agent-reflection

[![CI](https://github.com/MukundaKatta/agent-reflection-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/MukundaKatta/agent-reflection-rs/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](#license)

A tiny, dependency-free building block for a **self-evaluation / reflection
loop** over LLM agent outputs.

In a reflection loop, an agent produces an output, critiques it, assigns a
quality score, and optionally proposes an improvement. `agent-reflection`
gives you a small, well-tested place to **record those reflections across
turns** so your loop can decide when an output is good enough, surface the best
candidate, or retry the failing ones.

The crate is intentionally model-agnostic and has **zero dependencies** — it
does not call any LLM. You supply the outputs, critiques, and scores; it stores
and summarizes them.

## Install

Add it to your `Cargo.toml`:

```toml
[dependencies]
agent-reflection = "0.1"
```

Or with cargo:

```sh
cargo add agent-reflection
```

## Usage

```rust
use agent_reflection::ReflectionStore;

fn main() {
    let mut store = ReflectionStore::new();

    // Each agent turn produces an output, a self-critique, and a score in [0.0, 1.0].
    store.record("first draft", "too vague", 0.4);
    store.record_with_suggestion(
        "second draft",
        "much clearer, minor nits",
        0.85,
        "tighten the closing sentence",
    );

    // How is the loop doing overall?
    println!("entries: {}", store.len());
    println!("average score: {:.2}", store.avg_score().unwrap());

    // Have we reached "good enough" (>= 0.7)?
    let accepted = store.passing(0.7);
    println!("accepted: {}", accepted.len());

    // Retry candidates: everything that still falls short.
    for r in store.failing(0.7) {
        println!("retry id {}: {}", r.id, r.critique);
        if let Some(hint) = &r.suggestion {
            println!("  hint: {hint}");
        }
    }

    // Pick the best output produced so far.
    if let Some(best) = store.best() {
        println!("best output: {:?} (score {:.2})", best.output, best.score);
    }
}
```

### Sketch of a reflection loop

```rust
use agent_reflection::ReflectionStore;

/// Keep generating + critiquing until an output passes the bar or we run out of tries.
fn reflect_until_good(
    mut generate: impl FnMut() -> (String, String, f64),
    threshold: f64,
    max_turns: usize,
) -> ReflectionStore {
    let mut store = ReflectionStore::new();
    for _ in 0..max_turns {
        let (output, critique, score) = generate();
        store.record(&output, &critique, score);
        if store.best().map(|b| b.passes(threshold)).unwrap_or(false) {
            break;
        }
    }
    store
}
```

## API

### `ReflectionResult`

A single reflection entry.

| Field        | Type             | Description                                      |
| ------------ | ---------------- | ------------------------------------------------ |
| `id`         | `usize`          | Stable index within its store.                   |
| `output`     | `String`         | The original output being evaluated.             |
| `critique`   | `String`         | The critique / self-evaluation text.             |
| `score`      | `f64`            | Quality score in `[0.0, 1.0]`.                   |
| `suggestion` | `Option<String>` | Suggested improvement, if any.                   |

- `passes(&self, threshold: f64) -> bool` — `true` when `score >= threshold`. A
  `NaN` score never passes.

### `ReflectionStore`

Accumulates `ReflectionResult` entries across turns.

| Method                                                    | Returns                  | Description                                                       |
| --------------------------------------------------------- | ------------------------ | ---------------------------------------------------------------- |
| `new()`                                                   | `ReflectionStore`        | Creates an empty store.                                          |
| `record(output, critique, score)`                        | `usize`                  | Records a reflection; returns its id.                           |
| `record_with_suggestion(output, critique, score, hint)`  | `usize`                  | Records a reflection with a suggested improvement.              |
| `get(id)`                                                 | `Option<&Result>`        | Looks up an entry by id.                                        |
| `len()` / `is_empty()`                                    | `usize` / `bool`         | Size of the store.                                              |
| `all()` / `iter()`                                        | `&[Result]` / iterator   | All entries in insertion order.                                 |
| `avg_score()`                                             | `Option<f64>`            | Mean score, or `None` when empty.                              |
| `passing(threshold)` / `failing(threshold)`              | `Vec<&Result>`           | Entries at/above or below a threshold.                          |
| `best()` / `worst()`                                      | `Option<&Result>`        | Highest- / lowest-scoring entry.                                |
| `clear()`                                                 | `()`                     | Removes all entries.                                            |

`&ReflectionStore` also implements `IntoIterator`, so you can write
`for r in &store { ... }`.

### Score normalization

Scores are **normalized on insertion** into `[0.0, 1.0]`: out-of-range values
are clamped and `NaN` is stored as `0.0`. This keeps comparisons total and
ordering operations (`best`, `worst`, `passing`, `failing`) panic-free even when
an upstream model emits a malformed score.

## Development

```sh
cargo build
cargo test
cargo fmt --check
cargo clippy --all-targets -- -D warnings
```

## License

Licensed under the [MIT License](https://opensource.org/licenses/MIT).
