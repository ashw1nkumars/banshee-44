# Identity reel

`reel.svg` is the motion identity of banshee-44: 10 scenes in 26.9 seconds, looping. It is drawn
in code (SVG and CSS, no video, no script), so GitHub plays it inline. `reel.mp4` is the same reel
at 1920x1080 and 30 fps for sharing, and `poster.png` is its closing frame. With reduced motion
turned on, the SVG shows the closing frame as a still.

Scenes:
1. Wordmark: `b44` types on.
2. Lockups: the mark on paper and on ink.
3. The orb: a dot sphere breathes, then latitude bands pulse in a wave as it speaks.
4. Text to sound: `Hello world.`, its phonemes, an illustrative mel strip and waveform.
5. Honest word error rate: 6.85 % synthesized against 4.76 % for real recordings.
6. Speed: 328x faster than real time, 11.8 ms to first audio on CPU, 91 ms in the browser.
7. Training: the acoustic and vocoder runs with their budgets and step counts.
8. CLI: the `banshee synth`, `bench` and `eval` commands.
9. Spec sheet: audio features, parameter counts, stack.
10. Lockup: the closing frame.

Every figure in the reel comes from this repository: `README.md` (Results, Design, Reproduce),
`results/full/eval.json`, `results/full/bench.json`, `results/full/results.json`,
`web/src/orb/sphere.ts` (700 points, 24 bands) and `tests/fixtures/cmudict_excerpt.dict` (phonemes).
The mel strip, the waveform and the orb dots are illustrative and carry no data; the step counters
run at constant speed and land on the real totals.

Type is Geist Mono (SIL Open Font License 1.1), converted to outlines.
