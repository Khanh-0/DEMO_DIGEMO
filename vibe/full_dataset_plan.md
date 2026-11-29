# Full Dataset Model Testing — Logic and Checklist

## Goal

Add a **Full Dataset** action next to the Dataset selector. It runs CRG-Net (internal key `CRG-3`), DiGemo, and DMCER over the complete test split without uploading a video and without exporting CSV.

## Existing logic reviewed

- `IEMOCAPPKLAdapter.get_test_dialogue_ids()` reads test dialogue IDs from PKL and uses `iemocap_6class_split.csv` for labels/timestamps.
- `MELDPKLAdapter.get_test_dialogue_ids()` maps native test PKL IDs to MELD CSV Dialogue IDs (`0..279`).
- CRG-Net and DiGemo consume PKL adapter utterances.
- DMCER consumes its own JSONL (`test.jsonl` / `iemocap_test.jsonl`).
- Single-dialogue `/predict-all` already runs the three models concurrently.
- Predictor instances are cached by `(dataset, model)`.

## Full Dataset flow

1. User selects MELD or IEMOCAP.
2. User clicks **Full Dataset**.
3. Frontend starts `POST /api/offline/full-dataset/start`.
4. Backend creates a background job and immediately returns `job_id`.
5. Three model workers run concurrently.
6. Each model iterates all test dialogue IDs and predicts each dialogue.
7. Backend aggregates only metrics:
   - processed/total dialogues
   - total utterances
   - correct predictions
   - accuracy
   - summed `infer_seconds`
   - predicted label counts
   - failed dialogue count and error samples
8. Frontend polls `GET /api/offline/full-dataset/status/<job_id>`.
9. UI displays progress and final aggregate cards/charts. It does not render utterance rows and does not enable CSV download.

## Performance rules

- Load each predictor once through the existing cache.
- Load each PKL adapter once per model worker.
- Cache DMCER JSONL samples once per predictor instance; never reread the entire JSONL per dialogue.
- Do not return all predictions in the status response.
- Keep internal model key `CRG-3`; display label is `CRG-Net`.

## Checklist

### A. Backend data/model logic
- [ ] A1. Cache DMCER JSONL samples by dialogue ID.
- [ ] A2. Add one-model full-test runner with aggregate metrics.
- [ ] A3. Verify aggregate accuracy uses label names matched by `utterance_id`.
- [ ] A4. Verify timing is sum of per-prefix `infer_seconds`.

### B. Background API
- [ ] B1. Add in-memory full-dataset job registry with lock.
- [ ] B2. Add start endpoint and validate dataset.
- [ ] B3. Run three model workers concurrently.
- [ ] B4. Add status endpoint with progress/results/errors.
- [ ] B5. Confirm no full prediction arrays are returned.

### C. Frontend
- [ ] C1. Add Full Dataset button next to Dataset selector.
- [ ] C2. Disable conflicting controls while full-dataset job runs.
- [ ] C3. Poll and display model progress.
- [ ] C4. Render total timing, accuracy, utterance/dialogue counts, and label distributions.
- [ ] C5. Hide/clear per-utterance table for Full Dataset mode.
- [ ] C6. Keep CSV download disabled in Full Dataset mode.

### D. Verification
- [ ] D1. Python compile/import checks pass.
- [ ] D2. JavaScript syntax check passes.
- [ ] D3. Invalid dataset returns HTTP 400.
- [ ] D4. Start endpoint returns job ID without waiting for completion.
- [ ] D5. Status response contains aggregate data only.
- [ ] D6. Smoke test with limited dialogues verifies all three model summaries.
- [ ] D7. Existing single-video Model Testing still works.
- [ ] D8. Real-time Demo routes remain unaffected.
