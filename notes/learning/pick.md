# Can the LLM PICK a melody from a narrow, code-built set? (agent "pick", 2026-12-23)

Owner's hypothesis: the LLM fails at prosody when it gets material without context, drawings it can't read, or no
prior search. Give it a NARROW search space prepared by code and a COMPARATIVE picture it can read, and it can
choose well. The earlier teach test only asked the LLM to invent a contour from example images (r 0.51, the same as
tables). This test asks it to choose instead. A scope addition from the owner, folded in: the LLM also steers the
SEARCH itself, and every choice gets an audio-cost proxy (how far PSOLA would have to push the Edge input).

Code: `bench/llm_pick.py` (`build`, `run img|tab`, `qrun`, `score`). It reuses `teach_retrieve` (load_bank,
retrieve, transplant, predict, rule_template) and `teach_eval` (split, metrics_one, call_llm). Per-utterance data,
PNGs, prompts and answers: `~/.cache/lektor-bench/learn/pick/` (`cands.json`, `cands-q.json`, `img/`, `raw/`,
`picks-*.json`, `results.json`, `score.txt`). nEMO is CC BY-NC-SA, so this note holds aggregates only.

## Set-up (measured)

- **Held-out lines**: teach_eval's 49-line split. 47 are left after the bank's low-alignment filter. These run on
  the **full bank** (4,252 usable lines), not the 488-line snapshot that teach used, so the blend is recomputed here.
- **Truth**: the held-out recording's per-syllable pitch (st against its median) and syllable lengths.
- **Retrieval pool**: the bank minus the target sentence (in every emotion) and minus the target speaker.
- **Reference** (stand-in for the film's actor): another speaker's reading of the same sentence with the same emotion.
  A seeded choice was available for 47 of 47 lines.
  - Caveat: it shares the target's text and syllable grid.
  - In the film the actor speaks English on another grid, so this reference is optimistic.
- **Candidates**: 7 per line, all on the target's syllable grid, each as [start st, end st, length factor]. Letters
  are shuffled per line (seeded):
  - nb1-nb3: retrieved neighbours, transplanted (k = 12, near-duplicates with pitch r > 0.9 dropped);
  - blend: the code's default and the baseline;
  - tpl: the rule template;
  - ref: the reference as is;
  - mix: pitch 0.5 ref + 0.5 blend, lengths as their geometric mean.
- **PNG**, one per line, ~1200 px wide:
  - one panel per candidate, with its letter in the corner;
  - the candidate in red and the reference as a bold grey line on every panel;
  - x = the target's syllables: labels on every strip, stressed syllables in bold with a yellow column, word
    boundaries as vertical lines;
  - y in st with gridlines every 2 st;
  - a length strip under each panel: red bars for the candidate, a grey outline for the reference.
  - I checked the PNGs by eye and revised the layout once (spacing between panels, syllable labels on top).
- **LLM**: `claude -p --model sonnet` (the teach mechanism: the PNG is opened with the Read tool, confined to `img/`;
  no API key). Batches of 4 lines.
  - The prompt has the sentence, the emotion, the syllables with stress, a short set of Polish rules (from
    patterns.md) and the PNG, or for the table control the same candidates as numbers.
  - The answer is a letter, an optional single shift (`[from, to, ±st]`, |shift| ≤ 4) and a one-line reason.
- **qimg (the LLM steers the search)**, two stages:
  - Stage 1: the LLM sees only the reference's PNG (contour + lengths), the sentence, the emotion label and the
    voice's gender. It returns a query: emotion class, accent syllable, end class (fall/level/rise), peak class
    (early/mid/late) and gender.
  - The code then retrieves with that emotion, gender and accent (teach_retrieve's accent warp and peak preference),
    puts examples whose own end and peak classes match first, and builds the same 7-candidate structure (qnb1-3,
    qblend, tpl, ref, qmix).
  - Stage 2: the LLM picks from that set's PNG, as in img.
- **Pilot**: 5 lines first; the answers were sensible. Then one pass over the 47 lines per condition. LLM calls: 52
  answers in all, the pilot included.

## Metrics (all against the held-out recording)

- **r**: Pearson r of per-syllable st. Higher is better.
- **st MAE**: in st, both sides centred on their median. Lower is better.
- **end dir**: does the fall/level/rise from the last stressed syllable to the end (1.5 st dead zone) match? Only on
  lines with a voiced end. Higher is better.
- **dur r**: r of log length factors. Higher is better.
- **Δ vs blend**: paired mean with a 95 % bootstrap CI; the sign-test p is for r.
- **Stretch cost (audio-quality proxy)**, against Edge's own reading of the same text (the PSOLA input):
  - Edge `pl-PL` Marek or Zofia by gender, rate 0, from abs's analysis cache.
  - It exists for **33 of 47 lines**: those with an Edge analysis of the same text and gender. I did not synthesise
    new Edge lines.
  - The score is placed in the human's speech time, the slot.
  - Per syllable: |log2(target length / Edge length)|, the share outside abs.md's 0.67-1.5× limit, |target st −
    Edge st|, and the share beyond ±8 st. Lower is better for all four.

## Results (n = 47 lines; cost columns on 33)

| condition | r ↑ | st MAE ↓ | end dir ↑ | dur r ↑ | Δr vs blend [95 % CI] | sign p | ΔMAE vs blend [95 % CI] | \|log2 dur\| ↓ | dur outside 0.67-1.5 ↓ | \|st shift\| ↓ | > 8 st ↓ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **code baseline: blend** | **0.52** | **1.75** | **0.76** | 0.79 | 0 | – | 0 | 0.29 | 0.11 | 2.34 | 0.010 |
| reference copied as is | 0.40 | 2.36 | 0.45 | 0.80 | −0.12 [−0.24, +0.01] | 0.14 | +0.61 [+0.39, +0.82] | 0.32 | 0.15 | 3.02 | 0.041 |
| mix (0.5 ref + 0.5 blend) | 0.52 | 1.85 | 0.55 | 0.84 | +0.01 [−0.07, +0.09] | 0.56 | +0.10 [−0.01, +0.21] | 0.28 | 0.09 | 2.50 | 0.014 |
| rule template | 0.49 | 1.88 | 0.72 | 0.79 | −0.02 [−0.06, +0.02] | 0.08 | +0.13 [+0.06, +0.20] | 0.33 | 0.16 | 2.23 | 0.003 |
| neighbour nb1 / nb2 / nb3 | 0.26 / 0.26 / 0.40 | 2.66 / 2.53 / 2.40 | 0.41-0.52 | 0.74-0.77 | −0.26 to −0.11 | ≤ 0.01 | +0.66 to +0.92 | 0.30-0.31 | 0.11-0.14 | 2.90-3.13 | 0.034-0.052 |
| random pick (mean over the 7) | 0.41 | 2.20 | 0.55 | 0.78 | −0.11 [−0.15, −0.06] | 0.00 | +0.46 | 0.31 | 0.13 | 2.72 | 0.027 |
| **LLM pick, image** (Sonnet) | 0.44 | 2.15 | 0.48 | 0.81 | −0.07 [−0.18, +0.04] | 0.16 | **+0.40 [+0.23, +0.58]** | 0.31 | 0.15 | 2.79 | 0.027 |
| LLM pick, image + its edit | 0.45 | 2.14 | 0.48 | 0.81 | −0.07 | 0.16 | +0.39 | 0.31 | 0.15 | 2.78 | 0.027 |
| **LLM pick, tables** (Sonnet) | **0.53** | 1.82 | 0.52 | 0.83 | +0.01 [−0.06, +0.09] | 0.65 | +0.07 [−0.03, +0.17] | 0.29 | 0.10 | 2.44 | 0.012 |
| **LLM query → code search → LLM pick (image)** | 0.50 | 1.90 | 0.52 | 0.84 | −0.02 [−0.10, +0.06] | 1.00 | +0.16 [+0.05, +0.27] | 0.28 | 0.11 | 2.46 | 0.014 |
| LLM-query search, its blend (no pick) | 0.47 | 1.84 | 0.62 | 0.80 | −0.05 [−0.10, −0.01] | 0.24 | +0.09 [+0.02, +0.16] | 0.29 | 0.10 | 2.33 | 0.011 |
| **oracle: best of the 7 by r** (ceiling of the set) | **0.69** | 1.82 | 0.62 | 0.80 | +0.18 [+0.12, +0.25] | 0.00 | +0.07 | 0.32 | 0.13 | 2.62 | 0.031 |
| oracle of the LLM-query set | 0.68 | 1.70 | 0.62 | 0.81 | +0.16 [+0.10, +0.24] | 0.00 | −0.04 | 0.32 | 0.13 | 2.62 | 0.030 |
| Edge's own melody, untouched (33 lines) | 0.34 | 2.94 | 0.59 | 0.72 | −0.14 | 0.08 | +1.13 | 0.16 | 0.00 | 0.05 | 0.000 |

What the LLM chose:
- **image**: ref 26, mix 14, blend 5, tpl 2;
- **tables**: mix 41, blend 3, tpl 2, nb3 1;
- **qimg**: qmix 41, qblend 5, qnb1 1.

It used the optional edit on 1 of 47 lines (image) and 0 of 47 (tables), which made no measurable change.

Queries: the LLM kept the given emotion label on 47 of 47 lines. It asked for:
- end: fall 37, level 6, rise 4;
- peak: early 25, mid 12, late 10.

## Reading

- **Image vs tables vs code**: tables (0.53) ≈ code (0.52) > image (0.44). On st MAE the image pick is clearly worse
  than the code: +0.40 st, CI clear of 0. The tables pick is level with the code.
- **The picture changed what the LLM picked, and for the worse.** With the image, it picked the candidate that
  overlaps the grey reference line (the reference itself) on 26 of 47 lines. Its reasons say so ("pasuje do
  referencji"). With numbers, it took the compromise (mix) 41 times.
  - Copying another speaker's reading is r 0.40 against the truth speaker, and its end direction matches on only
    0.45 of lines. Two speakers differ a lot, which teach already measured.
  - So the picture made "look like the reference" the dominant cue, and in this set-up that is the wrong cue.
- **The search space is good, but the LLM can't find what is good in it.**
  - The best of the 7 reaches r 0.69 (+0.18 over the code, CI clear of 0). Part of that is selection on noise: it
    is the best of 7 against one speaker.
  - The LLM's picks sit between a random pick (0.41) and the code (0.52). None of the three LLM conditions captures
    any of the oracle's headroom.
  - The cue that would identify the oracle (this particular speaker's choices) isn't in the picture.
- **LLM-driven search**: no gain. The query-built set has the same ceiling (0.68 vs 0.69).
  - The LLM always kept the emotion label and asked for mostly "fall, early", which the code's fixed query already
    implies.
  - Its blend is slightly worse than the code's (−0.05, CI just below 0). The end and peak filter reorders the
    neighbours away from the best structural matches.
  - The final pick (qmix, 41 of 47) ties with the tables pick.
- **Audio cost**: every condition asks for about the same PSOLA work:
  - mean |log2 length ratio| 0.28-0.33 (about ±22 %);
  - 9-16 % of syllables outside 0.67-1.5×;
  - |st shift| 2.2-3.1 st;
  - ≤ 5 % of syllables beyond ±8 st.
  - The reference and the single neighbours cost the most (3.0-3.1 st, 3-5 % beyond 8 st). The template, blend and
    mix are the gentlest.
  - The LLM's picks cost what their candidates cost. No condition trades accuracy for quality in a useful way.
  - Much of the length cost is the slot itself: Edge untouched already needs 0.16 just to fit the human's speech
    time.

## Does the hypothesis hold?

Here, no:
- A narrow, code-built set plus a readable comparative picture did not let the LLM choose better than the code's
  blend.
- The picture made it worse: it anchors on visual overlap with the reference.
- Narrowing the search space is necessary (the bare LLM was r 0.13 in teach), but it is not enough on its own.

Two caveats limit how far this generalises:
- **The truth is one other speaker.** In the film there is no "truth" speaker. Following the actor is the point,
  and a listener would judge plausibility plus "sounds like the actor", not r against a third person. Here, choosing
  the reference is penalised by construction, through inter-speaker variation (r ≈ 0.27-0.39 between speakers,
  teach.md). An A/B listening test with the owner is the right judge for "follow the actor" picks.
- n = 47, one model (Sonnet), one pass. Differences under ~0.1 in r are noise. The MAE gap for the image pick is the
  only LLM result clear of the noise.

## What would make the picture more useful

1. **Show what the choice depends on, not just the shapes.** Annotate each panel with a code-computed verdict per
   rule:
   - does it end low (Δ end in st);
   - where is the peak;
   - the largest upward step;
   - its corpus-likeness z (teach's `pz`) for this emotion.
   This would make the LLM compare against Polish norms, not only against the reference.
2. **Say what the reference is for.** Tell the LLM to take the reference's accent placement and emphasis but the
   corpus's ending and range. Better still, give it a "ref-informed" candidate built by code (reference peak warped
   onto the blend: `predict(accent=...)`). The LLM's job is then deciding *whether* the actor's deviation is
   intentional, which is exactly what the corpus can't know.
3. **Fewer, more different candidates** (3-4: corpus-safe blend, actor-following, one contrasting neighbour). Use
   the real English actor's contour in the film case, where following him is the goal and the judge is a listener.
4. **Judge by listening, not by r against a third speaker.** For "follow the actor" decisions, the metric should be
   owner A/B picks (mos/naturalness gates), with r kept only as a sanity bound.

## Reproduce

```
P=~/.cache/lektor-bench/learn/teach/venv/bin/python   # has matplotlib
nice -n 19 $P bench/llm_pick.py build                  # ~15 s, 47 PNGs
$P bench/llm_pick.py run img --model sonnet            # 12 calls (cached in raw/)
$P bench/llm_pick.py run tab --model sonnet
$P bench/llm_pick.py qrun --model sonnet               # 12 query calls + 12 pick calls
$P bench/llm_pick.py score                             # table above -> results.json
```
