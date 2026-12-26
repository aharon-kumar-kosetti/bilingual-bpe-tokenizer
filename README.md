# Telugu–English byte-pair encoding

What happens if English and Telugu get an equal vote in a tokenizer?

I trained two byte-level BPE tokenizers on the same 35,398 sentence pairs. Both had room for 763 merges. One picked the most frequent pair across the corpus. The other gave each language half the vote, even when one language had more bytes to begin with.

**Equal weighting saved 2.77% of English tokens and cost 3.44% more Telugu tokens.** I wanted shorter sequences in both languages. At 1,024 vocabulary entries, raw counts came closer to that goal.

![Change in token count on 5,067 validation pairs. English fell 2.77 percent and Telugu rose 3.44 percent.](experiments/token-change.svg)

## Where did the tokens go?

Look at the middle of *government*. The weighted model learned to keep the `n` with `over`. In *ప్రభుత్వం* (government), the same model split off the `భ`.

| Word | Raw counts | Equal weighting |
|---|---|---|
| government | `g` · `over` · `n` · `ment` | `g` · `overn` · `ment` |
| ప్రభుత్వం | `ప్రభ` · `ు` · `త్వ` · `ం` | `ప్ర` · `భ` · `ు` · `త్వ` · `ం` |

Across the whole vocabulary, the number of learned tokens containing Latin characters rose from 286 to 356. Those containing Telugu characters fell from 442 to 371. The same trade-off showed up in all three validation sources.

Both tokenizers recovered every input exactly across 20,268 round trips. These are sentence-level validation results on Amazon MASSIVE and two AI4Bharat BPCC subsets. The test split remains unused.

[Results by source and confidence intervals](experiments/1024.md) · [Recorded metrics](experiments/1024.json) · [Data and attribution](DATA.md)

## Try it on one sentence

With Python 3.14 and [uv](https://docs.astral.sh/uv/), run these commands from the repository root. The small examples are included. You can try the tokenizer without downloading the research corpus.

```sh
uv run --frozen -m tokenizer train --english examples/english.txt --telugu examples/telugu.txt --output demo-model.json
uv run --frozen -m tokenizer inspect demo-model.json examples/mixed.txt
```

The demo runs out of pairs after 101 merges. Look for the word `Python` in the output. The model saw it in training and can encode it in one token. The unfamiliar emoji `👋🏽` takes eight byte tokens. Both survive decoding.

```python
from tokenizer import Model, encode, decode

model = Model.load("demo-model.json")
text = "నేను Python నేర్చుకుంటున్నాను 👋🏽"
ids = encode(text, model)
assert decode(ids, model) == text
```

## How the vote works

Suppose one pair occurs 50 times among 100 English pairs and never in Telugu. Another occurs 90 times among 300 Telugu pairs and never in English. Raw BPE picks 90 over 50. Equal weighting picks 50% over 30%. When a pair occurs in both languages, the [scoring function](tokenizer/pairs.py) averages its two shares.

The [splitter](tokenizer/pretokenizer.py) keeps Telugu vowel signs with their letters before training. The [trainer](tokenizer/trainer.py) counts pairs inside chunks, updates only chunks affected by each merge and recalculates the language totals. Both runs used the same splitter, whitespace rules and tie-breaker.

## Run the experiment

Prepare the [paired corpus](DATA.md) first. BPCC requires access from its publisher. The models and raw data stay local. Full training needs a fresh output directory.

```sh
uv run --frozen -m tokenizer.experiment
uv run --frozen -m tokenizer.evaluate
```

The comparison lands in `artifacts/bpe-1024/validation.json`. To run the tests without the corpus, use `uv run --frozen -m unittest discover -s tests -v`.

The next question is whether the trade-off persists at 4,096 and 8,192 IDs. [Design notes](DESIGN.md) describe the controls for that comparison.

## Origins

I started with the [CodeCrafters tokenizer challenge](https://codecrafters.io/challenges/tokenizer). My original solution is in [app/main.py](app/main.py). The bilingual trainer, data preparation and experiments live in [tokenizer/](tokenizer/). I used OpenAI Codex for implementation, testing, analysis and documentation.
