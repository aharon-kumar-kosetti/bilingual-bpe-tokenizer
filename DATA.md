# Paired Telugu and English data

## Expanded corpus used for the 1,024-ID run

| Split | MASSIVE | BPCC Wiki | BPCC Daily | Total pairs |
|---|---:|---:|---:|---:|
| Training | 10,859 | 22,891 | 1,648 | 35,398 |
| Validation | 1,977 | 2,859 | 231 | 5,067 |
| Test | 2,941 | 2,866 | 265 | 6,072 |

After preparing MASSIVE, place the original AI4Bharat BPCC files at data/raw/bpcc/daily/tel_Telu.tsv and data/raw/bpcc/wiki/tel_Telu.tsv. Run `uv run --frozen -m tokenizer.bpcc` once to create data/bilingual-v1. Use `--corpus data/bilingual-v1` for training. The builder refuses to replace an existing output directory.

Credit AI4Bharat, Gala et al. (2023), [IndicTrans2](https://github.com/AI4Bharat/IndicTrans2#license), [BPCC](https://huggingface.co/datasets/ai4bharat/BPCC). The authors list BPCC-H-Daily and BPCC-H-Wiki under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The separate bpcc-seed-latest aggregate is excluded pending source-level license confirmation. Its local snapshot shares 13,122 exact bilingual pairs with Wiki.

The reader parses quoted TSV records by field name and checks both language tags. IDs use the subset and one-based record number, excluding headers. Source checksums identify the snapshots. Each BPCC pair is assigned by the SHA-256 of its original English string modulo ten. Buckets zero and one are test and validation respectively. The rest are training. Existing MASSIVE records take priority over incoming matches, including when a new test candidate matches an existing training example. Within BPCC, the test partition takes priority, followed by validation and training. The filters below apply globally. No original article IDs are supplied in these TSVs, so different sentences from one article may appear in different partitions. Report this as a sentence-level split.

## MASSIVE baseline

The first corpus uses Amazon MASSIVE 1.0, copyright Amazon.com Inc. or its affiliates, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the [official release](https://github.com/alexa/massive) and [dataset card](https://huggingface.co/datasets/AmazonScience/massive). The local derivative selects two locales, joins by request ID, filters and deduplicates pairs, and keeps the original utterance strings. The license is copied alongside the output. Keep the attribution and change description with any redistributed derivative.

## Reproduce locally in PowerShell

Use a fresh destination. The archive contains all languages, but preparation reads only en-US, te-IN and LICENSE. No cloud credentials are required.

~~~powershell
New-Item -ItemType Directory -Force data/raw
curl.exe -fL https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.0.tar.gz -o data/raw/massive-1.0.tar.gz
uv run --frozen -m tokenizer.corpus
uv run --frozen -m tokenizer train --corpus data/massive --size 1024 --output massive-1024.json
~~~

The final command starts a full training run. For a quick integration check use size 270. To rebuild without overwriting the original, pass --output data/rebuild to tokenizer.corpus and compare split hashes in the two manifests.

## Selection rules

1. Verify the pinned archive SHA-256 and match unique IDs across locales. Stop on a missing ID or mismatched source partition. Retain only id, split, en and te. Each JSON line is one pair. No annotations or worker IDs enter training.
2. Keep the publisher's splits instead of randomly resplitting translations. Reject replacement characters, NULs and pairs missing a Latin character on the English side or a Telugu character on the Telugu side. This is a script check, not a language classifier.
3. Process test first, then validation, then train, in ascending ID order within each. For comparison only, normalize to NFC, case-fold and collapse punctuation and whitespace. Reject a pair if either side matches a retained key in the same language.
4. Also compare sets of overlapping four-code-point substrings. Reject Jaccard similarity of at least 0.85, meaning the shared set covers at least 85% of the union. Check rare substrings first for speed. The threshold is a heuristic. Paraphrases can survive and similar but distinct requests may be removed.
5. Record counts, rejection reasons, source and output checksums, tool versions and byte totals in manifest.json. Training verifies the training checksum and split labels and takes each utterance as its own document. Validation is for selecting settings. Test is reserved for final measurements.

## Local snapshot

| Partition | Original pairs | Retained pairs | English bytes | Telugu bytes |
|---|---:|---:|---:|---:|
| Train | 11,514 | 10,859 | 381,422 | 1,151,040 |
| Validation | 2,033 | 1,977 | 68,917 | 206,405 |
| Test | 2,974 | 2,941 | 101,747 | 307,263 |

These are filtered subsets. Report results under that description, not as official benchmark scores. Short localized assistant requests are useful for matching topics across languages. They cannot establish performance on long articles, naturally mixed conversations, Romanized Telugu or code. A candidate for independent general-domain evaluation is [AI4Bharat IN22-Gen](https://huggingface.co/datasets/ai4bharat/IN22-Gen). It is access-controlled and was not downloaded. Audit overlap with training before using it.
