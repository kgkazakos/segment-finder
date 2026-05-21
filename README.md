# segment-finder

**Automated behavioural segmentation from usage and survey data, with LLM-generated segment profiles.**

`segment-finder` takes a flat table of users or survey respondents and finds the natural groups inside it — then turns each group into a readable, analyst-facing profile. The clustering core is rule-based, deterministic, and runs fully offline. LLM enrichment, which writes the persona narratives, is **on by default** and ships with three first-class backends.

Part of the [CPR Orbital Series](https://github.com/kgkazakos) — open-source infrastructure for AI-native product research.

![segment-finder UI](docs/screenshot.png)

---

## The problem

Most teams already have the data to segment their users — activity logs, plan tiers, survey scores, device mix. What they don't have is the time to keep re-running clustering by hand, picking a defensible number of segments, and then writing up what each one actually *means* for non-analysts. So segmentation either doesn't happen, or it happens once and goes stale in a slide.

`segment-finder` collapses that loop: point it at a CSV, get back well-characterised segments and a draft profile for each.

## What it does

- **Finds segments automatically.** K-means on standardised features, with the number of segments chosen for you by sweeping a range and picking the strongest silhouette — or fix it yourself with `-k`.
- **Explains every segment.** For each group it surfaces the distinctive features: which numeric signals run high or low, and which categories over-index, with the underlying numbers.
- **Writes the profiles.** Optional LLM enrichment turns each characterisation into a neutral segment name, a grounded summary, characteristics, likely needs, and recommended next research steps.
- **Reports separation honestly.** A silhouette score and a plain-language separation band ("well separated" → "overlapping") so you know when the structure is real and when it's thin.
- **Stays model-agnostic.** Rule-based core needs zero API calls. LLM layer supports **Claude Opus, Gemini 3.1 Pro, and GPT-5.5** out of the box.

## Install

```bash
pip install segment-finder            # rule-based core
pip install "segment-finder[llm]"     # + all three LLM backends (enrichment on by default)
pip install "segment-finder[ui]"      # + Streamlit UI
pip install "segment-finder[all]"     # everything
```

Per-provider extras are also available: `[anthropic]`, `[gemini]`, `[openai]`.

Set the API key for whichever backend you use, e.g. `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, or `OPENAI_API_KEY`.

## Usage

### CLI

```bash
# Auto-pick the number of segments, LLM enrichment ON (default backend: Claude Opus)
segment-finder find users.csv

# Fix four segments, switch backend
segment-finder find users.csv -k 4 --llm-backend gemini

# Stay fully offline (rule-based only)
segment-finder find users.csv --no-llm

# Machine-readable output for pipelines / CI
segment-finder find users.csv --json-output > segments.json

# Restrict or exclude columns
segment-finder find users.csv --include weekly_active_days --include nps
segment-finder find users.csv --drop signup_source

# List the LLM backends
segment-finder backends
```

### UI

```bash
streamlit run segment_finder/app.py
```

Upload a file (or use the bundled 290-user sample), choose auto or fixed segment count, pick a backend, and read the profiles inline. Download the full result as JSON.

### Python

```python
import pandas as pd
from segment_finder import find_segments
from segment_finder.llm import enrich_segments

df = pd.read_csv("users.csv")
result = find_segments(df)                       # rule-based, auto-k
result = enrich_segments(result, backend="claude")  # add LLM profiles

for seg in result.segments:
    print(seg.id, seg.label, seg.size, seg.llm_profile.name if seg.llm_profile else "")
```

### Expected input

One row per user / respondent. Columns can be:
- **Numeric** — activity counts, frequency, tenure, NPS, Likert scores, etc.
- **Categorical (low cardinality)** — plan tier, device, role, region, segment tags.

Identifier and free-text columns (anything that looks like an `id`, `email`, `name`, timestamp, or near-unique string) are detected and excluded automatically. Use `--include` to override.

## How it works

1. **Prepare** — infer feature types, median-impute numerics and mode-impute categoricals, z-score numerics, one-hot + scale categoricals.
2. **Cluster** — K-means (fixed seed for reproducibility); auto-select `k` by silhouette when not specified.
3. **Profile** — for each segment, compute standardised mean differences (numeric) and log-lift (categorical) to rank distinctive features, and generate a short auto-label.
4. **Enrich** *(optional, on by default)* — a DSPy `ChainOfThought` predictor turns the characterisation into a persona, grounded strictly in the supplied statistics.

## What this is — and what it is not

- It **is** a way to get a fast, reproducible, defensible first cut at segmentation, and a draft of what each segment means.
- It **is not** a source of ground truth about who your users are. The clusters are a function of the features you feed in and the algorithm's assumptions.
- LLM-generated profiles are **hypotheses for an analyst to react to**, never validated descriptions of real people. They are deliberately constrained to the measured statistics, but they can still over-reach. Treat names and narratives as starting points to challenge, not labels to ship.
- Separation scores are **probe signals**, not verdicts. A high silhouette means the groups are geometrically distinct, not that they are the *right* or *meaningful* groups for your decision.

## Part of the CPR Ecosystem

`segment-finder` sits in the **S5 — Quant & mixed methods** wave of the CPR Orbital Series and pairs naturally with:

- [**max-diff-analyzer**](https://github.com/kgkazakos) — preference structure that can become a segmentation feature.
- [**survey-cleaner**](https://github.com/kgkazakos) — clean the survey export before you segment it.
- [**quant-qual-bridge**](https://github.com/kgkazakos) — link the segments you find here back to qualitative insight threads.
- [**persona-forge**](https://github.com/kgkazakos) — turn validated segments into controlled, consistent synthetic personas.
- [**Synthetic User Council**](https://github.com/kgkazakos/synthetic-user-council) — stress-test segment framing through multi-agent persona debate.

## License

MIT © Kostas Kazakos
