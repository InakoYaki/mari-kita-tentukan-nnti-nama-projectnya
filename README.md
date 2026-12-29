# mari-kita-tentukan-nnti-nama-projectnya

## Dataset v5

Generate the expanded 28k/4k/4k synthetic dataset:

```powershell
python generate_dataset_final.py --out data-v5
```

Smoke test:

```powershell
python generate_dataset_final.py --out .tmp-v5-smoke --n-train 100 --n-dev 20 --n-test 20
```

The v5 generator adds English prompts, more natural composed prompts, wider identifier formats, and hard negatives. It writes `train.jsonl`, `dev.jsonl`, `test.jsonl`, `labels.json`, and `stats.json`.

Before retraining, confirm `stats.json` reports zero shared PII values between splits and zero test skeletons also present in train.
