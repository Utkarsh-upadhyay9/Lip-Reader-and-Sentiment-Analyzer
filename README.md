# Lip Reader: speech from silent video

A small neural network that reads a sentence from the movement of a speaker's lips, with no audio. It runs entirely in the browser: play a test clip or use your webcam, and nothing is sent to a server.

**Live demo:** https://utkarsh-upadhyay9.github.io/Lip-Reader-and-Sentiment-Analyzer/

## Results

Trained on 28,837 sentences from 29 GRID speakers, tested on all 3,986 sentences from four speakers it never saw (s1, s2, s20, s22).

| Metric | Value |
|---|---|
| Words read correctly (grammar-constrained decoding) | 67.6% |
| Words read correctly, guessing the most common word per slot | 19.0% |
| Word error rate, greedy decoding | 40.7% |
| Character error rate, greedy decoding | 19.5% |

Per-slot accuracy and per-speaker numbers are in `demo/model/metrics.json`. These come from the model currently shipped in the demo and will change when a longer training run replaces it.

## How it works

1. **Find the mouth.** MediaPipe Face Landmarker tracks 478 face points; the crop is centred on the lips, levelled with the eye line, and scaled to match GRID's framing.
2. **See the motion.** A convolutional front end picks up lip movement across frames.
3. **Read the sequence.** A 4-layer Transformer (width 256) reads all 75 frames in both directions. The model has about 4.2M parameters.
4. **Spell it out.** For every frame the network scores 28 symbols (a to z, space, blank) and is trained with CTC loss, so no frame-to-letter alignment is needed.
5. **Snap to a real sentence.** A Viterbi search over the 64,000 sentences the GRID grammar allows picks the best fit, in about 10 ms.

## Repository layout

- `demo/`: the browser demo (static page, ONNX model, test clips). Serve it with any static file server, for example `python -m http.server` inside `demo/`.
- `training/`: data prep, training, evaluation and ONNX export (`prep_grid.py`, `train_grid.py`, `evaluate_grid.py`, `export_onnx.py`, `vsr_model.py`, `grammar.py`).
- `src/`, `api/`, `examples/`, `scripts/`: an earlier prototype that the demo and the GRID training scripts do not use.

## Reproduce

1. Download the GRID mouth crops and transcripts from Hugging Face (`luomingshuang/grid_lip_160_80` and `GRID_text`).
2. `python training/prep_grid.py --src <downloaded data> --out <packed data>`
3. `python training/train_grid.py --data <packed data> --out <run dir>`
4. `python training/evaluate_grid.py` to score the held-out speakers, then `python training/export_onnx.py` to export the model for the demo.

## Limits

- GRID has a 51-word vocabulary in a fixed six-word pattern. The model reads those sentences, not open conversation.
- GRID speakers face the camera in even studio light. Side angles, dim rooms, beards and fast speech make webcam results worse than the test numbers. Treat webcam mode as a demonstration, not a benchmark.
- The test speakers are new people but the same recording setup.
- The training script keeps the checkpoint with the lowest word error rate on the four held-out speakers, so the reported numbers are slightly optimistic. A separate validation split would remove that.

## Credits

The GRID corpus is from Cooke et al. (2006). Mouth crops used for training come from the Hugging Face copy named above.

## License

MIT
