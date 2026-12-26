# Backend architecture (brief)

## Crate layout

```
crates/
  llm-core/    What the page and the server share: saving and loading a
               model, answering a prompt, the browser's memory limits.
  llm-server/  Native binary: a companion GPU training server for the
               "Remote" training backend (see training.md).
  wasm-app/    wasm-bindgen glue: one WasmLLM class for the browser.
frontend/
  index.html, style.css, app.js   The page.
  worker.js                       Owns the wasm module, off the main thread.
  db.js                           IndexedDB: sources, models, the model
                                   library, machine benchmarks, settings,
                                   run history.
  project.js                      The whole-project (.snp) file format.
  settings-schema.js              What a stored settings record may hold;
                                   db.js and project.js both check it.
```

The model, its CPU reference and its WGSL and CUDA kernels are
[hmmly-ml](https://github.com/biffjezos/hmmly-ml); tokenizer, corpus,
document and prompt handling are hmmly-media. Both are pinned by commit in
each `Cargo.toml` and tested there.

`llm-core` is the root workspace's one member. `wasm-app` and `llm-server`
each declare their own `[workspace]`.

## Concurrency

- One Web Worker owns the wasm module and everything GPU-related;
  `app.js` (the main thread) never touches it directly.
- Training and CPU-preferred inference share that one worker but don't
  block each other: CPU generation deliberately skips the "GPU busy"
  guard and yields to the event loop via a macrotask after every token,
  which is what lets an in-flight GPU training step's buffer readback
  run in between. GPU-preferred generation does take the same guard
  training uses, and is refused once (not queued) if the GPU is busy.

## Checkpoint format

- A model is an hmmly-ml model artifact (tokenizer, shape, weights,
  training state). The optimizer's state is a second artifact that loads
  only beside the model it was saved with.
- The whole-project `.snp` format (see [project.md](project.md)) wraps
  both alongside a JSON header for corpus/history/settings.

## Build and run

```
cargo test                                          # llm-core only
cargo test --manifest-path crates/llm-server/Cargo.toml

rustup target add wasm32-unknown-unknown
cargo install wasm-pack
RUSTFLAGS="-C target-feature=+simd128" \
  wasm-pack build crates/wasm-app --release --target web --out-dir ../../frontend/pkg
cd frontend && python3 -m http.server 8000
```

Serve over HTTP — module workers and `fetch` don't work from `file://`.

A pull request runs `.github/workflows/ci.yml`: lint, tests, the CUDA
compile and the page build (`build.yml`). A push to `dev`/`main`/`master` runs
`deploy.yml`, which builds the page the same way, builds and publishes the
server image, and only then publishes the page to GitHub Pages. It does not
train or ship a model.
Nothing is fetched or compiled inside the browser.

## Constraints

- Uploads are plain text only — no PDF/DOCX parsing.
- `llm-server` needs a real GPU to run; software adapters are refused.
