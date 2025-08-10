# Datasets Integration

This project supports large-scale lip reading datasets via JSONL manifest files.

## Manifest Format
Each line is a JSON object:
```
{
  "video_path": "relative/or/absolute/path.mp4",
  "text": "spoken transcription",
  "speaker_id": "optional speaker",
  "language": "en"
}
```

## Creating Manifests
Use provided helper (future): `scripts/create_manifest.py` or generate with a shell pipeline:
```
find /data/lrs3/train/video -name '*.mp4' | sed 's|^|{"video_path": "&", "text": ""}|'
```
Then merge with transcription metadata.

## Large Public Datasets (Obtain separately)
- LRS2 (Oxford) – Registration required.
- LRS3 TED – Public; includes alignment files.
- LRW / LRW-1000 – Word-level datasets.
- AVSpeech – Large-scale (no transcripts quality filtering needed).

(You must download under their licenses; not redistributed here.)

## Using Manifests in Training
```
python scripts/train_model.py \
  --config config.yaml \
  --epochs 50 \
  --train-manifest data/train_manifest.jsonl \
  --val-manifest data/val_manifest.jsonl
```

## Performance Tips
- Pre-extract lip ROIs to speed loading.
- Convert videos to a uniform FPS before training.
- Cache intermediate numpy tensors for repeated epochs.
- Use multiple workers (num_workers) tuned to I/O.

## Roadmap
- Add phoneme alignment ingestion.
- Add CTC decoding path.
- Add manifest creation utility.
- Add dataset stats script.
