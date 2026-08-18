# Operating Refinements — jcode repo

Agent-maintained operating lessons for this workspace. Maintained via /refine.
Each entry: imperative + one-line evidence + date. Keep total under 8 KB or
injection stops (refuse-not-truncate). Snapshot before modify → .jcode/refinements.history/.

## Testing

- Run jcode-tui tests single-threaded: `cargo test -p jcode-tui --lib -- --test-threads=1 --skip test_prompt_entry_shimmer_color_moves_across_positions --skip right_fact_stack_uses_neutral_gray_except_for_context_usage` (CI ci.yml L356 is the authority; multi-threaded runs deadlock on this 12-core machine for 80+ min, stuck-set differs every run, each stuck test passes in <2s alone; also set COLORTERM=truecolor or palette-topology tests fail on quantization). Evidence: 2026-08-17 baseline-vs-mine dual runs, identical 4 env-flaky failures. [2026-08-17]

## Development decisions

- Default new capabilities to the skill layer (~/.agents/skills, .claude/skills, trivial tier, no compile, no daemon restart). Promote into Rust core only after the skill version demonstrably cannot do the job (e.g. needs unconditional prompt injection with size caps, TUI integration). Evidence: /refine itself was over-engineered into core in hours where a SKILL.md + existing prompt-overlay.md covered ~80%; /refine commit e1d51c86c. [2026-08-17]
