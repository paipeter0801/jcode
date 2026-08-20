// Tests for the two frame-hot-path memos: the per-frame `info_widget_data`
// memo (`frame_info_widget_data`) and the transcript-keyed `context_snapshot`
// cache. Both exist purely as performance measures, so these tests pin the
// scoping contracts that make them safe rather than the caching mechanics.

/// The widget-data memo must collapse the multiple reads that happen while
/// composing one frame, but never serve data from a previous frame: a state
/// change stays invisible until the frame epoch advances (as `ui::draw` does
/// once per frame), and the next read after the bump must reflect it.
#[test]
fn info_widget_data_memo_is_scoped_to_the_frame_epoch() {
    let mut app = create_test_app();
    app.advance_command_suggestions_epoch();

    let before = crate::tui::TuiState::frame_info_widget_data(&app);
    // Same epoch: a second read is served from the memo...
    let memoized = crate::tui::TuiState::frame_info_widget_data(&app);
    assert_eq!(memoized.queue_mode, before.queue_mode);

    // ...even when state changed underneath mid-frame, proving no recompute.
    app.queue_mode = !app.queue_mode;
    let stale = crate::tui::TuiState::frame_info_widget_data(&app);
    assert_eq!(
        stale.queue_mode, before.queue_mode,
        "within one frame epoch the memo must not recompute"
    );

    // A new frame recomputes from current state.
    app.advance_command_suggestions_epoch();
    let refreshed = crate::tui::TuiState::frame_info_widget_data(&app);
    assert_ne!(
        refreshed.queue_mode, before.queue_mode,
        "advancing the frame epoch must pick up state changes"
    );
}

/// The context snapshot must be served from the cache while the transcript
/// inputs the key covers are unchanged (no per-TTL rescan), and a message
/// append — which changes the key — must force a recompute that folds current
/// state back in.
#[test]
fn context_snapshot_serves_cache_until_transcript_inputs_change() {
    let mut app = create_test_app();
    app.session.id = "context-snapshot-memo-test".to_string();

    let first = crate::tui::TuiState::context_snapshot(&app);
    assert!(
        first.fresh,
        "no compaction lock contention in a single-threaded test"
    );

    // `context_info`'s static fields are rebuilt per turn without bumping
    // `context_revision`; only the fallback TTL covers them. Serving the
    // memoized snapshot means this tweak is not yet visible...
    app.context_info.system_prompt_chars += 10_000;
    let cached = crate::tui::TuiState::context_snapshot(&app);
    assert_eq!(
        cached.info.as_ref().map(|info| info.system_prompt_chars),
        first.info.as_ref().map(|info| info.system_prompt_chars),
        "unchanged transcript inputs must serve the cached snapshot"
    );

    // ...but appending a message changes the key and forces a full recompute,
    // which folds the current context_info back in.
    app.session.messages.push(StoredMessage {
        id: "context-snapshot-memo-append".to_string(),
        role: Role::User,
        content: vec![ContentBlock::Text {
            text: "hello".to_string(),
            cache_control: None,
        }],
        display_role: None,
        timestamp: None,
        tool_duration_ms: None,
        token_usage: None,
    });
    let recomputed = crate::tui::TuiState::context_snapshot(&app);
    let info = recomputed
        .info
        .expect("fresh snapshot must carry context info");
    assert_eq!(
        info.system_prompt_chars, app.context_info.system_prompt_chars,
        "a message append must trigger a recompute"
    );
    assert_eq!(info.user_messages_count, 1);
}
