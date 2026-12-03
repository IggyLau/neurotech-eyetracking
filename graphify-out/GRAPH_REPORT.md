# Graph Report - neurotech-eyetracking  (2026-12-03)

## Corpus Check
- cluster-only mode — file stats not available

## Summary
- 1523 nodes · 3946 edges · 82 communities (72 shown, 10 thin omitted)
- Extraction: 93% EXTRACTED · 7% INFERRED · 0% AMBIGUOUS · INFERRED: 257 edges (avg confidence: 0.89)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `cb732f15`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- Community 0
- Community 1
- Community 2
- Community 3
- Community 4
- Community 5
- Community 6
- Community 7
- Community 8
- Community 9
- Community 10
- Community 11
- Community 12
- Community 13
- Community 14
- Community 15
- Community 16
- Community 17
- Community 18
- Community 19
- Community 20
- Community 21
- Community 22
- Community 23
- Community 24
- Community 25
- Community 26
- Community 27
- Community 28
- Community 29
- Community 30
- Community 31
- Community 32
- Community 33
- Community 34
- Community 35
- Community 36
- Community 37
- Community 38
- Community 39
- Community 40
- Community 41
- Community 42
- Community 43
- Community 44
- Community 45
- Community 46
- Community 47
- Community 48
- Community 49
- Community 50
- Community 51
- Community 52
- Community 53
- Community 54
- Community 55
- Community 56
- Community 57
- Community 58
- Community 59
- Community 60
- Community 61
- Community 62
- Community 63
- Community 64
- Community 65
- Community 66
- Community 67
- Community 68
- Community 69
- Community 70
- Community 71
- Community 72
- Community 73
- Community 74
- Community 75
- Community 78

## God Nodes (most connected - your core abstractions)
1. `detect_pupil()` - 51 edges
2. `process()` - 46 edges
3. `DetectorParams` - 45 edges
4. `record()` - 41 edges
5. `build()` - 37 edges
6. `load_config()` - 36 edges
7. `calibrate_from_session()` - 35 edges
8. `build_steps()` - 28 edges
9. `Camera` - 27 edges
10. `run_ui()` - 27 edges

## Surprising Connections (you probably didn't know these)
- `test_screen_target_dot_is_bigger_and_marker_still_found()` --uses--> `TargetSequence`  [INFERRED]
  tests/test_scene_calibration.py → src/eyetrack/calibration/targets.py
- `test_off_for_video_files()` --uses--> `Camera`  [INFERRED]
  tests/test_camera_watchdog.py → src/eyetrack/capture/camera.py
- `test_demo_runs_the_fixed_steps()` --calls--> `build_steps()`  [INFERRED]
  tests/test_worldview.py → src/eyetrack/protocol.py
- `test_calibration_screen_shows_camera_views_away_from_the_target()` --uses--> `TargetSequence`  [INFERRED]
  tests/test_scene_calibration.py → src/eyetrack/calibration/targets.py
- `test_only_arithmetic_has_just_that_part()` --uses--> `ProtocolDisplay`  [INFERRED]
  tests/test_protocol.py → src/eyetrack/protocol.py

## Import Cycles
- None detected.

## Communities (82 total, 10 thin omitted)

### Community 0 - "Community 0"
Cohesion: 0.06
Nodes (44): box(), build(), best_pose(), cam_box(), clip_pose(), hexagon(), place_clip(), print_pose() (+36 more)

### Community 1 - "Community 1"
Cohesion: 0.05
Nodes (30): build_result(), check_available(), _colour(), draw_caption(), draw_masks(), pick_object(), Segmenter, predict() (+22 more)

### Community 2 - "Community 2"
Cohesion: 0.09
Nodes (29): bar_cross(), battery_box(), frame_box(), hinge_cross(), length(), main(), mirrored(), option_b2() (+21 more)

### Community 3 - "Community 3"
Cohesion: 0.08
Nodes (18): measure_radius(), target_directions(), fit_eye_model(), angle_between(), EyeModel, fallback_model(), fit_radius_to_targets(), err() (+10 more)

### Community 4 - "Community 4"
Cohesion: 0.09
Nodes (18): _frame_rms(), has_sound(), load_wav(), parse_number(), run_answer_test(), save_wav(), score_answer_test(), score_answers() (+10 more)

### Community 5 - "Community 5"
Cohesion: 0.11
Nodes (23): open_world_view(), eye_sides(), align_camera(), align_two_cameras(), align_zone(), AlignState, assess_alignment(), listen() (+15 more)

### Community 6 - "Community 6"
Cohesion: 0.13
Nodes (16): aim_angle_deg(), assemblies(), camera_plate(), camera_to_world(), clip(), cradle(), export_assembly(), export_scene_meshes() (+8 more)

### Community 7 - "Community 7"
Cohesion: 0.15
Nodes (19): build_front(), build_temple(), clip_box(), collides(), faceted_step(), fit_report(), fold_limit(), footprint() (+11 more)

### Community 8 - "Community 8"
Cohesion: 0.08
Nodes (17): align_samples(), build_camera_calibration(), camera_angular_error_degrees(), camera_pixel_ray(), centre_and_top(), combine_eyes(), JeoMapper, _poly_from_dict() (+9 more)

### Community 9 - "Community 9"
Cohesion: 0.11
Nodes (15): aoi_metrics(), assign_aoi(), heatmap(), overlay_heatmap(), draw_gaze_frame(), draw_gaze_ray(), epochs_report(), _eye_inset() (+7 more)

### Community 10 - "Community 10"
Cohesion: 0.12
Nodes (17): drop_frames(), evaluate(), ground_truth_files(), gt_events(), gt_saccade_amplitude(), human_ceiling(), load_recording(), px_to_deg() (+9 more)

### Community 11 - "Community 11"
Cohesion: 0.15
Nodes (17): brightness_features(), detect_video(), first_t_ns(), _fixation_scene_xy(), _frame_t_ns(), _json_default(), load_markers(), load_scene_times() (+9 more)

### Community 12 - "Community 12"
Cohesion: 0.11
Nodes (21): TargetSequence, calibration_check(), calibration_exposure(), calibration_gate_screen(), cmd_answer_test(), cmd_benchmark(), cmd_board(), cmd_calibrate() (+13 more)

### Community 13 - "Community 13"
Cohesion: 0.12
Nodes (13): detect_all_markers(), detect_marker_track(), poly_features(), PolyMapper, target_points(), validation_error(), detect_markers(), get_dictionary() (+5 more)

### Community 14 - "Community 14"
Cohesion: 0.12
Nodes (8): _apply_all(), find_units(), _libusb(), _open_all(), _set_controls(), UVCControls, test_controls_already_set_are_not_written_again(), test_find_units_reads_camera_terminal_and_processing_unit()

### Community 15 - "Community 15"
Cohesion: 0.13
Nodes (17): build_steps(), dot(), fixation(), draw(), intro(), draw(), ProtocolDisplay, span_trials() (+9 more)

### Community 16 - "Community 16"
Cohesion: 0.11
Nodes (14): apply_binary_threshold(), check_contour_pixels(), check_ellipse_goodness(), edge_weight(), ellipse_contrast(), filter_contours_by_area_and_return_largest(), get_dark_seeds(), get_darkest_area() (+6 more)

### Community 17 - "Community 17"
Cohesion: 0.11
Nodes (9): _ours_ivt(), _ours_step(), _pymovements(), _remodnav(), run(), _score(), match_events(), event_kwargs() (+1 more)

### Community 18 - "Community 18"
Cohesion: 0.18
Nodes (9): _as_result(), cmd_live(), PupilResult, _polyline(), PupilTrace, with_trace(), _r(), test_trace_ignores_low_confidence_and_draws_gaps() (+1 more)

### Community 19 - "Community 19"
Cohesion: 0.09
Nodes (23): events, adaptive_k, amplitude_noise_factor, bridge_gap_ms, duration_bias_samples, fill_gap_ms, merge_gap_ms, method (+15 more)

### Community 20 - "Community 20"
Cohesion: 0.17
Nodes (11): gaze_to_eye_image(), _rot(), sphere_ellipse(), test_voice_onset_catches_quiet_speech_and_ignores_key_clicks(), test_voice_onset_finds_speech_after_silence(), test_wav_round_trip(), _recording(), test_each_detector_finds_the_synthetic_saccades() (+3 more)

### Community 21 - "Community 21"
Cohesion: 0.13
Nodes (15): parse_digits(), arithmetic_trials(), clean_pupil_trace(), span_responses(), Trial, _pupil(), test_alignment_checks_position_size_and_rate(), test_arithmetic_trials_three_levels_interleaved() (+7 more)

### Community 22 - "Community 22"
Cohesion: 0.16
Nodes (5): annotate(), make_excerpts(), _row(), Video, write_clip()

### Community 23 - "Community 23"
Cohesion: 0.19
Nodes (8): camera_status(), CamStats, compose(), render_tile(), _sparkline(), _feed(), test_pupil_stats_and_tile_rendering(), test_stats_measure_fps_and_dropped_frames()

### Community 24 - "Community 24"
Cohesion: 0.17
Nodes (5): draw_live(), live_stats_text(), _runs(), draw_status(), Status

### Community 25 - "Community 25"
Cohesion: 0.15
Nodes (7): _count_kinds(), _fmt(), LiveWriter, _make_processor(), _process_main(), _run_one(), _Stats

### Community 26 - "Community 26"
Cohesion: 0.13
Nodes (9): draw_inset(), inset_view(), new_session_dir(), place_insets(), record(), SideViews, _small(), test_draw_inset_puts_the_eye_view_bottom_right() (+1 more)

### Community 27 - "Community 27"
Cohesion: 0.24
Nodes (16): detect_pupil(), DetectorParams, eye_image(), _screen_reflection(), test_closed_eye_is_not_a_confident_pupil(), test_edge_method_finds_pupil(), test_edge_method_ignores_arc_hidden_by_reflection(), test_finds_pupil_center_and_size() (+8 more)

### Community 28 - "Community 28"
Cohesion: 0.15
Nodes (15): run_ui(), after_calibrate(), after_process(), config_file(), do_scan(), log(), make_board(), on_close() (+7 more)

### Community 29 - "Community 29"
Cohesion: 0.10
Nodes (20): pupil, block, edge_margin, edge_penalty, glint_kernel, max_aspect, max_size_ratio, median_blur (+12 more)

### Community 30 - "Community 30"
Cohesion: 0.25
Nodes (14): detect_events(), step_trace(), _flat_with_noise(), test_adaptive_threshold_rises_with_noise(), test_amplitude_noise_filter_rejects_noise_saccades(), test_bridging_finds_a_saccade_hidden_in_a_tracking_gap(), test_duration_bias_correction_subtracts_one_sample(), test_gap_fill_recovers_saccades_next_to_lost_frames() (+6 more)

### Community 31 - "Community 31"
Cohesion: 0.16
Nodes (8): build_config(), command(), latest_calibration(), after_record(), sessions(), test_build_config_sets_camera_indices(), test_commands_follow_the_mode(), test_sessions_newest_first_and_latest_calibration()

### Community 32 - "Community 32"
Cohesion: 0.19
Nodes (7): flat(), main(), preset(), test_mode_roles(), test_record_writes_videos_timestamps_and_meta(), test_three_camera_mode_records_both_eyes_and_scene(), _video()

### Community 33 - "Community 33"
Cohesion: 0.16
Nodes (6): BoardSequence, layout_cm(), say(), target_labels(), write_board_pdf(), test_board_layout_and_pdf()

### Community 34 - "Community 34"
Cohesion: 0.19
Nodes (9): draw_eye(), draw_scene_gaze(), eye_gaze(), eye_models_from_calibration(), preview(), _tile(), mode_roles(), test_preview_draws_gaze_ray_from_calibration_eye_models() (+1 more)

### Community 35 - "Community 35"
Cohesion: 0.14
Nodes (17): eye2_camera, exposure, flip, fourcc, fps, height, index, mirror_preview (+9 more)

### Community 36 - "Community 36"
Cohesion: 0.32
Nodes (12): cmd_check(), blink_checks(), Check, check(), dropped_frames(), epoch_checks(), fixation_checks(), format_report() (+4 more)

### Community 37 - "Community 37"
Cohesion: 0.24
Nodes (8): crop(), eval_video(), find_videos(), load_conditions(), load_labels(), run(), subsets(), summarise()

### Community 38 - "Community 38"
Cohesion: 0.22
Nodes (9): load_config(), _merge(), report_lines(), f(), test_check_grades_a_processed_session(), test_process_session_end_to_end(), _write_session(), test_arithmetic_report_per_level() (+1 more)

### Community 39 - "Community 39"
Cohesion: 0.22
Nodes (5): CameraInsets, eye_view(), place_strip(), scene_view(), draw_result()

### Community 40 - "Community 40"
Cohesion: 0.20
Nodes (7): to_gray(), coarse_pupil(), detect_pupil_edges(), _ellipse_distance(), _perimeter(), detect_pupil_pl(), _detector()

### Community 41 - "Community 41"
Cohesion: 0.19
Nodes (6): Calibration, _poly_to_dict(), calibrate_from_session(), _print_calibration(), resolve_inputs(), test_two_eye_board_calibration_with_asymmetric_cameras()

### Community 42 - "Community 42"
Cohesion: 0.19
Nodes (7): default_backend(), open_capture(), _is_mono(), list_cameras(), measure_mode(), probe(), scan_cameras()

### Community 43 - "Community 43"
Cohesion: 0.22
Nodes (9): _camera(), FakeCapture, _feed(), test_full_rate_does_nothing(), test_low_rate_resends_uvc_then_reopens(), test_off_for_video_files(), test_recovery_resets_the_steps(), test_reopens_back_off_while_the_camera_stays_down() (+1 more)

### Community 44 - "Community 44"
Cohesion: 0.21
Nodes (7): blink_mask(), classify_dropouts(), detect_blinks(), _runs(), test_blink_merge_and_low_confidence_dropouts(), test_blinks_vs_dropouts_vs_closed(), test_dropouts_classified_by_brightness()

### Community 45 - "Community 45"
Cohesion: 0.15
Nodes (8): _fake_cams(), _filmed_screen(), test_calibration_screen_shows_camera_views_away_from_the_target(), test_check_with_scores_an_existing_calibration(), test_preview_uses_the_picked_cameras(), test_process_draws_combined_gaze_on_the_scene(), test_screen_target_dot_is_bigger_and_marker_still_found(), test_swapped_cameras_give_a_clear_message_not_a_crash()

### Community 46 - "Community 46"
Cohesion: 0.14
Nodes (13): eye_model, fallback_ratio, plausible_radius, radius_px, pupil_size, baseline_ms, epoch_end_ignore, epoch_labels (+5 more)

### Community 47 - "Community 47"
Cohesion: 0.20
Nodes (7): assign_roles(), classify(), is_mono(), run_dashboard(), scan(), test_assign_roles_takes_nir_cameras_as_the_eyes(), test_classify_tells_nir_from_colour_and_black()

### Community 48 - "Community 48"
Cohesion: 0.20
Nodes (3): Camera, open_role(), open_cams()

### Community 49 - "Community 49"
Cohesion: 0.19
Nodes (4): step_signal(), make_viewer(), part_window(), step_labels()

### Community 50 - "Community 50"
Cohesion: 0.19
Nodes (5): OnlineProcessor, OnlineSizeCheck, test_load_eye_model_from_summary(), test_online_processor_on_synthetic_frames(), test_size_check_uses_only_past_frames()

### Community 52 - "Community 52"
Cohesion: 0.22
Nodes (3): Frame, StreamWriter, ReplayCamera

### Community 53 - "Community 53"
Cohesion: 0.17
Nodes (5): cmd_realtime_bench(), _eye_model_arg(), load_eye_model(), compare_with_offline(), resolve_video()

### Community 54 - "Community 54"
Cohesion: 0.36
Nodes (7): dim(), draw(), joint(), overview(), render(), section(), silhouette()

### Community 55 - "Community 55"
Cohesion: 0.21
Nodes (5): adaptive_threshold(), _dt_ms(), rms_s2s(), summary(), velocity()

### Community 56 - "Community 56"
Cohesion: 0.18
Nodes (3): analyze(), DigitVoice, _phases()

### Community 57 - "Community 57"
Cohesion: 0.31
Nodes (6): cam(), gaze_dir(), main(), project(), pupil_ring(), ring()

### Community 58 - "Community 58"
Cohesion: 0.22
Nodes (7): apply(), cycle_role(), default_picks(), pick_cameras(), send_scene_uvc(), test_camera_picker_prefers_the_nir_cameras_and_cycles_roles(), test_picker_suggests_the_configured_scene_camera_unless_an_eye_has_it()

### Community 59 - "Community 59"
Cohesion: 0.36
Nodes (3): OnlineBlinks, test_online_blinks_match_offline_classifier(), test_online_blinks_report_camera_gaps()

### Community 60 - "Community 60"
Cohesion: 0.40
Nodes (7): TrackerStatus, rows(), status_of(), test_draw_status_marks_bottom_right_only(), test_each_failure_is_flagged(), test_good_tracking_is_ok(), test_no_new_frames_is_lost()

### Community 61 - "Community 61"
Cohesion: 0.20
Nodes (10): distance_cm, dwell_s, marker_cm, spread_deg, calibration, aruco_dict, board, method (+2 more)

### Community 62 - "Community 62"
Cohesion: 0.20
Nodes (10): eye_camera, exposure, flip, fourcc, fps, height, index, mirror_preview (+2 more)

### Community 63 - "Community 63"
Cohesion: 0.31
Nodes (4): baseline_correct(), clean_diameter(), marker_epochs(), summary()

### Community 64 - "Community 64"
Cohesion: 0.31
Nodes (6): _frames(), _stream(), _submit_all(), test_record_replay_writes_live_results_next_to_raw_video(), test_worker_counts_dropped_frames_when_full(), test_worker_processes_every_frame_in_order()

### Community 65 - "Community 65"
Cohesion: 0.33
Nodes (3): arm_section(), clip_at(), main()

### Community 66 - "Community 66"
Cohesion: 0.22
Nodes (9): blinks, eyelid_rise, lighting_drop, max_blink_confidence, max_duration_ms, merge_gap_ms, method, min_duration_ms (+1 more)

### Community 67 - "Community 67"
Cohesion: 0.22
Nodes (9): scene_camera, diagonal_fov_deg, exposure, flip, fourcc, fps, height, index (+1 more)

### Community 68 - "Community 68"
Cohesion: 0.33
Nodes (7): write_board_session(), cam_angle(), current(), head(), to_px(), truth(), board_session()

### Community 70 - "Community 70"
Cohesion: 0.29
Nodes (7): realtime, backend, enabled, eye_model, flush_rows, late_ms, queue_frames

### Community 71 - "Community 71"
Cohesion: 0.43
Nodes (3): OnlineSaccades, test_online_saccade_ignores_noise_bursts_and_dropouts(), test_online_saccade_speed_is_offline_gradient_delayed_one_frame()

### Community 72 - "Community 72"
Cohesion: 0.33
Nodes (6): digit_span, baseline_s, interpolate_max_ms, lowpass_hz, min_usable, off_track_px

### Community 74 - "Community 74"
Cohesion: 0.40
Nodes (5): recording, eye2_codec, eye_codec, output_dir, scene_codec

## Knowledge Gaps
- **1 isolated node(s):** `eyetrack`
  These have ≤1 connection - possible missing edges. (Counts symbols only; 557 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **10 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `process()` connect `Community 11` to `Community 32`, `Community 3`, `Community 5`, `Community 38`, `Community 41`, `Community 9`, `Community 10`, `Community 12`, `Community 44`, `Community 17`, `Community 20`, `Community 55`, `Community 30`, `Community 63`?**
  _High betweenness centrality (0.023) - this node is a cross-community bridge._
- **Are the 2 inferred relationships involving `detect_pupil()` (e.g. with `test_preview_draws_gaze_ray_from_calibration_eye_models()` and `test_preview_puts_live_gaze_on_the_scene()`) actually correct?**
  _`detect_pupil()` has 2 INFERRED edges - model-reasoned connections that need verification._
- **What connects `eyetrack` to the rest of the system?**
  _1 weakly-connected nodes found - possible missing edges._
- **Should `Community 0` be split into smaller, more focused modules?**
  _Cohesion score 0.05594679186228482 - nodes in this community are weakly interconnected._
- **Why does `Segmenter` connect `Community 1` to `Community 5`?**
  _High betweenness centrality (0.023) - this node is a cross-community bridge._
- **Should `Community 1` be split into smaller, more focused modules?**
  _Cohesion score 0.05336951605608322 - nodes in this community are weakly interconnected._
- **Why does `run_ui()` connect `Community 28` to `Community 32`, `Community 38`, `Community 12`, `Community 25`, `Community 31`?**
  _High betweenness centrality (0.022) - this node is a cross-community bridge._