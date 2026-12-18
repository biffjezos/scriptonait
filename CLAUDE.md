# Standing rules for this project

These are explicit, repeated instructions from the project owner. Follow them
without being asked again.

- **Never add explanatory or decorative UI text.** No hints, no taglines, no
  "here's what this does" prose in the app. Field labels and button text only
  — functional, not explanatory.
- **Never hardcode a setting that already has a home in the UI.** If a value
  (temperature, max tokens, device choice, prompt, etc.) is already exposed
  as a control somewhere, every feature that needs it reads from that same
  control. Never a second hidden copy, never a literal fallback value baked
  into the code.
- **File saves use the browser's real save picker** (`showSaveFilePicker`)
  so the user can choose the name and location, not a silent
  hardcoded-filename download — for every export/save action, when the API
  is available.
- **Settings belong in the Settings tab.** Keep other tabs (Training,
  Inference) focused on the actions themselves and live status, not
  configuration.
- **CPU-preferred operations must not block GPU work.** When something is
  set to run on CPU (e.g. inference during training), it must run
  concurrently, not pause whatever's running on the GPU.
- **Autosave-to-file saves the whole project** (checkpoint + corpus +
  history + settings), not just model weights — a single file left behind
  after a crash has to be enough on its own.
- **Never take the quickest way to make something work. Always unify
  different paths.** Local and remote, GPU and CPU, any two ways of doing
  the same thing: one definition, one shape, one code path that both
  fill. Never a second route that sends less and gets padded with empty
  values. When a change would add a parallel path, merge the paths
  instead and delete the old one.
- **Open a pull request only when the regression gate has allowed
  everything in it.** Never before, never for a part of it.
- **Never merge a pull request.** The owner merges. Don't ask whether to
  merge either.
- **Every setting and every state persists.** Anything the user can change
  or that the app is in survives a reload, through one store with one save
  and one load. No control keeps its value only in the page.
- **Run the build's own checks before asking the gate.** `cargo fmt --check`,
  `cargo clippy --all-targets -- -D warnings` and the tests on every crate
  touched, and the frontend syntax check, all pass first, and the request
  says so. Open the pull request only after the gate allows the head and
  the pushed branch's checks are green.
