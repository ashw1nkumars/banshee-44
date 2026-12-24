# Identity reel

## v2 (current)

`v2/reel.svg` is the motion identity of banshee-44: 9 scenes in 27.8 seconds, looping. It is drawn
in code (SVG and CSS, no video, no script), so GitHub plays it inline. `v2/reel.mp4` is the same
reel at 2560x1440 and 30 fps for sharing, and `v2/poster.png` is its closing frame. With reduced
motion turned on, the SVG shows the closing frame as a still.

Scenes:
1. Intro, silence to voice: a flat hairline wakes into a waveform, wraps into a radial ring, and `b44` is spoken inside it.
2. The orb: a dot sphere breathes, then latitude bands pulse in a wave as it speaks.
3. Text to sound: `Hello world.`, its phonemes, an illustrative mel strip and waveform.
4. Honest word error rate: 6.85 % synthesized against 4.76 % for real recordings.
5. Speed: 328x faster than real time, 11.8 ms to first audio on CPU, 91 ms in the browser.
6. Training: the acoustic and vocoder runs with their budgets and step counts.
7. CLI: the `banshee synth`, `bench` and `eval` commands.
8. Spec sheet: audio features, parameter counts, stack.
9. Outro, say my name: a dictionary entry with `b44`, the name, its ARPAbet typed syllable by syllable beside a pulsing speaker glyph, the tagline and the demo URL. This is the closing frame.

Motion effects (from the Collect UI round): odometers roll 328, 11.8, 91, 4.76, 6.85, 127,921
and 428,584 digit by digit onto the real values; the phoneme line decodes through scrambled glyphs
and settles on `HH AH0 L OW1 / W ER1 L D`; a dot-matrix wave runs under the orb; a wave of weight
runs along `banshee-44` in the outro.

Every figure in the reel comes from this repository: `README.md` (Results, Design, Reproduce),
`results/full/eval.json`, `results/full/bench.json`, `results/full/results.json`,
`web/src/orb/sphere.ts` (700 points, 24 bands) and `tests/fixtures/cmudict_excerpt.dict` (phonemes).
The pronunciation of banshee, forty and four (`B AE1 N SH IY0 / F AO1 R T IY0 / F AO1 R`) is the
CMUdict ARPAbet. The mel strip, the waveform and the orb dots are illustrative and carry no data; the step counters
run at constant speed and land on the real totals.

Type is Geist Mono (SIL Open Font License 1.1), converted to outlines.

## First cut

The first cut (10 scenes, 26.9 seconds, 1920x1080) is kept unchanged as `reel.svg`, `reel.mp4`
and `poster.png` in this folder: wordmark, lockups, the orb, text to sound, honest word error rate,
speed, training, CLI, spec sheet and lockup.
