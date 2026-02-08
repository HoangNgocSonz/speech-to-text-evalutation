# STT Evaluation

## Run evaluation

```bash
python -m stt_eval.transcribe_folder --audio_dir audio --out_dir results --ext .mp3 --language en
```

## Dataset layout

Each audio sample is identified by its filename stem `<stem>`.

- `audio/<stem>.<ext>`: audio file
- `reference/<stem>.txt`: ground-truth transcript (**required**)
- `reference/<stem>.keywords.json` (or `<keyword_dir>/<stem>.keywords.json`): keywords (**required**)
- `reference/<stem>.facts.json`: clinical facts ground truth (**optional**; required when using Healthcare mode in the UI)

The UI supports uploading a new audio file together with its transcript/keywords (and optional facts.json), and deleting an audio with its corresponding ground-truth files.


## Generate facts template (Step 9 helper)

### In the UI (Add audio)
In the **Add audio** modal, paste your reference transcript, then click **Generate from transcript** under *Facts JSON*.
This calls `POST /api/facts/template` and fills a draft `facts.json` that you should review.

### CLI (batch)
Generate a draft `reference/<stem>.facts.json` from an existing `reference/<stem>.txt`:

```bash
python -m scripts.generate_facts_template --transcript reference/<stem>.txt
# add --force to overwrite
```

