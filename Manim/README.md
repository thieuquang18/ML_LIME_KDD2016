# LIME Manim Animation

Run from the project root: .\Manim\BUILD_WINDOWS.cmd
Requirements: Manim 0.22.1, FFmpeg and FFprobe.

1. Render 12 scenes at 1920x1080, 30 fps.
2. Align visual chapters to the supplied local narration timing.
3. Overlay the preserved subtitle strip and mux original narration audio.

No external TTS service is called. Keep Video/narration_audio.m4a,
Video/narration_subtitles.mp4, Video/narration_timing.json and narration_vi.txt.
The narration hash prevents accidental mismatch after editing the script.
Final output: Video/Manim_Final.mp4.
Manim/media is generated and can be deleted after a successful build.

Method: Ribeiro, Singh, Guestrin (KDD 2016), DOI 10.1145/2939672.2939778.
Chart values: the group's synthetic experiment, loaded from Source/results.

The timing manifest also records audio/subtitle SHA-256 hashes. After an
intentional asset replacement, verify text, audio, subtitle content and timing
against each other before recording new hashes. Hashes verify file identity,
not the meaning or synchronization of the narration.
