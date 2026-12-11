# Dec 12 submission: video, `.npz`, receipt

Due **Dec 12, 11:59 PM** on Brightspace. Upload three things, and nothing else (the report and
code are due Dec 21):

1. the 4-minute presentation video;
2. `<team_name>.npz`, frozen-encoder embeddings in `score.py`'s format;
3. the line starting with `receipt` that `python score.py --test <team_name>.npz` prints.

Slides and speaker notes (full script with timings, plus an appendix that explains every
method and figure): https://claude.ai/artifact/F3Chvb7m26e56AqDH6Ai31

## 1. Choose the run on val, before anyone runs `--test`

Running `--test` on several files and keeping the best one selects on the test set. Choose
one run from the val numbers below (`results/baselines.md`, seed 0, MSE on z-scored labels,
lower is better), then run `--test` once on that file.

| run | linear (val) | kNN (val) | mean of the two | pooled RankMe |
|---|---|---|---|---|
| VICReg | 0.3083 | **0.2616** | **0.2850** | 61.88 |
| SIGReg | **0.2433** | 0.3841 | 0.3137 | 1.92 |
| No regularizer | 0.3732 | 0.3072 | 0.3402 | 54.57 |
| SVReg | 0.2553 | 0.5381 | 0.3967 | 8.20 |

VICReg is best on kNN and on the mean of both probes, and it does not collapse. SIGReg is
best on linear but collapses to about 2 directions. If our own criterion has a val result by
then, it is a candidate under the same rule. Write the choice and the reason down here:

- Chosen run: `____` (val linear `____`, kNN `____`), decided on `____` by `____`.

## 2. Make `<team_name>.npz` (machine with the data and the checkpoints)

This Mac has neither. Use the machine that trained the runs (the RTX 4090 that ran
`scripts/run_pipeline.py`) or HPC, with `THE_WELL_DATA_DIR` set; `score.py` reads the dataset
to check every id and label.

If the pipeline's export is still there, copy it (it is the file behind the val numbers above):

```bash
cp embeddings/vicreg-seed0.npz <team_name>.npz
```

Otherwise export it again. The export is deterministic, so it gives the same embeddings:

```bash
python scripts/export_npz.py --config $JEPA_CKPT_DIR/active_matter-4frames-cnn-jepa-vicreg-seed0/config.yaml --ckpt $JEPA_CKPT_DIR/active_matter-4frames-cnn-jepa-vicreg-seed0/last.pt --out <team_name>.npz
```

Replace `vicreg` with the chosen run's `run_name` in both commands. Without `JEPA_CKPT_DIR`,
the checkpoints are in `./checkpoints`.

Check it on val first. It must print the val numbers of the chosen run in
`results/baselines.md` (VICReg: linear 0.3083, kNN 0.2616):

```bash
python score.py <team_name>.npz
```

## 3. One person runs `--test`, once

```bash
python score.py --test <team_name>.npz
```

- Name the file `<team_name>.npz` **before** this step: the receipt prints the file name.
- The receipt's `file` field is the SHA-256 of the file's bytes. Upload exactly this file and
  don't export it again afterwards.
- Copy the whole line that starts with `receipt` into the Brightspace submission.
- Keep the printed test MSE and the receipt line for the report (for example in
  `results/test_receipt.md`).
- Never commit the `.npz` (it is in `.gitignore`).

## 4. Record the video

- Fill in the placeholders first: team name and members on the cover, and the criterion
  slide (or say its left column out loud and delete the right card, as its notes say).
- Main talk: the first 11 slides, about 240 seconds in total (timings are in each slide's
  notes). The appendix is for questions and the report; it is not in the video.
- If it runs long, move "Why SIGReg collapses here" to the appendix first, then shorten the
  setup slide.
- Record by presenting the deck full screen with any screen recorder, for example QuickTime
  (File > New Screen Recording) or Zoom, and check the length is at most 4:00.

## Checklist

- [ ] Run chosen on val, reason written above
- [ ] `<team_name>.npz` scored on val, numbers match `results/baselines.md`
- [ ] `score.py --test` run once by a human, receipt line saved
- [ ] Slides: team name, members, criterion slide filled in
- [ ] Video at most 4:00
- [ ] Brightspace: video, `<team_name>.npz`, receipt line
