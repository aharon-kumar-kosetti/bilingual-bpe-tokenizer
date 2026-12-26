# Bilingual tokenizer design

## Decision rule

Measure Telugu and English independently. For each language, calculate the percentage change in total tokens on identical held-out documents against a named baseline. Negative is better. A win on both requires **both changes below zero**. A tie in one language and improvement in the other counts as no regression. Publish trade-offs even when neither condition holds.

Use validation data to choose the configuration that minimizes the worse of the two percentage changes at each vocabulary size. Break ties by the smaller average change, then configuration name. Freeze choices before opening the test set. Report mixed-script, Romanized Telugu and code results separately. Shorter sequences alone do not establish better model quality.

## Pipeline and interfaces

| Module under tokenizer/ | Contract |
|---|---|
| pretokenizer.py | split(text) yields ordered, nonempty chunks whose concatenation exactly matches text |
| pairs.py | count_pairs(ids) counts overlapping adjacent pairs inside one chunk |
| trainer.py | train(english, telugu, **settings) returns a Model containing ranked merges and training metadata |
| encoder.py | encode(text, model) returns ordinary token IDs |
| decoder.py | decode(ids, model) reconstructs bytes, then decodes UTF-8 once |
| model.py | Save and validate versioned JSON with splitter settings, ranks, reserved IDs and corpus manifest digest |

Leave app/main.py independent. Use identical chunking during bilingual training and inference. Each document starts a fresh sequence. Related documents may share context at model input time through explicit boundaries. No pair spans documents or chunks.

### Split without rewriting

1. Accept valid UTF-8. Preserve casing, normalization form, punctuation, CRLF and all whitespace.
2. Group consecutive whitespace in its own chunk. Repeated indentation can compress while words stay reusable at any position.
3. Use the locked regex library's extended grapheme clusters as scanning units. Join adjacent letter clusters into words, including attached marks. Split directly adjacent Telugu and Latin letters at script changes. Keep digits in runs. Preserve other clusters individually, including emoji sequences and isolated marks.
4. Compare with a variant that attaches a single ASCII space before a word to that word when the whitespace run is exactly one space.

These boundaries restrict merges. Individual tokens may still contain partial UTF-8 sequences. Never decode tokens individually.

### Learn shared merges

Start with byte IDs 0–255. Count pairs separately per language over all chunks, retaining multiplicity. An empty or one-token chunk contributes zero. Let E and T be total current pair occurrences, and e and t the counts of a candidate pair. Missing counts are zero.

| Active pools | Ranking value to maximize |
|---|---|
| Both | e × T + t × E |
| English only | e |
| Telugu only | t |
| Neither | Stop |

With both active, dividing the ranking value by 2ET gives the equal-weight normalized score. The integer comparison avoids floating-point tie errors. Evaluate the union of pairs. On ties choose the smallest numeric pair in lexicographic order. For example, counts of 50/100 and 0/200 yield 0.25, while 30/100 and 50/200 yield 0.275. The shared pair wins.

Replace every non-overlapping occurrence left to right in both pools with ID 256 + merge rank, starting at rank zero. For AAA the pair AA counts twice but merges only once. Recompute counts and totals after each merge. Stop at budget or exhaustion. The trainer stores one sequence per distinct chunk and tracks its frequency in each language. A reference test checks that the resulting merge history matches a full recount.

### Model format and inference

Use total budgets of 1,024, 4,096 and 8,192 IDs including five controls. This allows 763, 3,835 and 7,931 merges respectively. Append system, user, assistant, end-of-text and padding IDs after the actual merges, in that order. Record actual size if training stops early.

Ordinary text always encodes literally, including strings resembling controls. Only an explicit structured input API inserts controls. Use end-of-text between documents. Decode structured inputs separately from plain text. Reject unknown IDs, forward references, duplicate merge pairs and malformed byte sequences.

Within each chunk repeatedly apply the available pair with the earliest learned rank. Concatenate decoded byte payloads across tokens before strict UTF-8 decoding. New IDs require model training or adaptation.

## Experiment status

The [1,024-ID run](experiments/1024.md) compared raw counts and equal weighting under identical splitting rules. [Data preparation](DATA.md) describes how the sentence pairs were split and deduplicated. The article boundaries were unavailable, so the bootstrap intervals treat sentences as the sampling unit.

The next comparison keeps the same scoring rules and varies the vocabulary budget. Changing the splitter or the treatment of whitespace at the same time would make the result harder to interpret.
