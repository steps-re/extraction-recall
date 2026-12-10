# Recapture

Estimate how much an LLM extraction pipeline misses, from two independent passes.

**Live:** https://steps-re.github.io/extraction-recall/

An extraction pipeline reports what it found, never what it missed. Run the same prompt twice, independently (pass 2 never sees pass 1), and the overlap tells you the size of what neither pass saw. That is Lincoln-Petersen, the estimator ecologists use to count fish. This repo is the calculator and the script.

Measured on 200 PhD dissertations, one strong model, one prompt, two blind passes, fuzzy match at 80: single-pass recall by field was 40% (released artifacts), 33% (unfinished work), 25% (quantitative results), 16% (negative results), 7% (rejected designs), 8% (lost to baseline). In a separate preregistered pilot on 500 theses, a second pass shown the first and asked only for what was missed added 22% more unfinished-work items and 49% more negative results per thesis. The pilot's overall verdict was inconclusive (one primary question upheld, the lost-to-baseline one inconclusive), and the added items were not checked for being genuinely new. Raw per-field counts (n1, n2, matched, N-hat) are in [`data/recall_capture_200theses.json`](data/recall_capture_200theses.json).

## Use

Browser: open the page, paste two passes (one item per line, or a JSON array), pick a match rule. Nothing leaves your browser.

Script, no dependencies:

    python capture_recapture.py pass1.txt pass2.txt --match fuzzy --threshold 0.80

Output is JSON: n1, n2, matched, Chapman N-hat with a 95% interval, per-pass recall, union recall.

## The estimator

    N_hat = (n1 + 1)(n2 + 1) / (m + 1) - 1
    var   = (n1 + 1)(n2 + 1)(n1 - m)(n2 - m) / ((m + 1)^2 (m + 2))

Recall for pass i is n_i / N_hat.

## Caveats that ride with every number

1. Equal catchability is assumed and false. Easy items get recaptured more, m is inflated, N-hat comes out low, recall looks better than it is. Read recall as an upper bound.
2. Two LLM passes are correlated observers. Same direction of bias. Two model families help, they do not fix it.
3. Fuzzy matching undercounts paraphrase, which pushes the other way. The biases do not cancel by any known amount. Report the match rule with the number.

A production two-pass whose second pass sees the first cannot feed this estimator. Its overlap is conditioned, not independent.

## Show HN post (draft)

**Title:** Show HN: Recapture, measure what your LLM extraction pipeline misses

I run LLM extraction over long documents and had no way to know what it missed. Ecologists solve this for fish: two independent captures, count the overlap, Lincoln-Petersen gives the population. Two blind passes over 200 PhD theses put single-pass recall at 7% to 40% depending on the field. Paste your own two passes and get the number, with the caveats that should travel with it. Nothing leaves the browser.

## License

MIT.
