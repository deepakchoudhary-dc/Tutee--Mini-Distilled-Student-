# First run: 75 real commit messages

**Result: rejected by the gate.** The student learned the format but not the
teacher's exact wording. No adapter was adopted and no git hook was installed.

- Run: `run-20261213T075346-4be733`
- Corpus: 75 real diffs from `psf/requests`, 60 train / 15 holdout
- Student: `Qwen/Qwen2.5-Coder-0.5B-Instruct`, NF4, rank 8, 1024-token window
- Hardware: Windows, NVIDIA GTX 1650 Ti (4 GB), Python 3.13.17
- Stack: torch 2.11.0+cu128, transformers 4.57.6, peft 0.22.0, bitsandbytes 0.50.2

| metric | student | untrained base | gate |
|---|---:|---:|---:|
| lexical match | 0.350 | 0.202 | ≥ 0.550 |
| format validity | 1.000 | 0.933 | ≥ 0.950 |
| margin over base | **+0.148** | — | ≥ +0.030 |
| holdout size | 15 | 15 | ≥ 15 |

The only failing condition is lexical match.

## Corpus

The corpus comes from the public `psf/requests` history, not from chat
transcripts and not from a model.

- 2,867 non-merge commits were scanned, dating from 2012-12-19 to 2026-12-03.
- 457 commits had a usable text diff: 220–3,400 characters, at least two
  changed lines, no binaries, locks, or images.
- 120 candidates were spread across the full history and across file kinds.
- 75 of them were labelled by the assistant acting as teacher. The unused 45
  were repetitive version bumps, CI bumps, and trivial duplicate typo fixes.
- The 75 labels cover 41 source changes, 16 test changes, 9 docs changes,
  4 CI changes, 4 dependency changes, and 1 mixed change. Dates run from
  2012-12-23 to 2026-06-08. Diff size is 256–3,274 characters, median 1,138.
- Every one of the 75 subjects is unique. 65 labels have a body. Prefixes:
  `fix` 27, `docs` 13, `test` 11, `refactor` 9, `chore` 6, `ci` 5, `feat` 2,
  `perf` 1, `revert` 1. Average label length is 143.5 characters.

The assistant wrote each label directly from the diff. No other model, local
teacher, or subagent was used. The labels were seeded into the ledger with the
same instruction and system prompt that the git hook uses at inference time
(`source = "seed"`, `client = "teacher"`), because this session was not routed
through the capture gateway. That is a deliberate limitation: it exercises
training and grading, not live proxying.

The 60/15 split is deterministic from the configured seed and the capture
fingerprints; rows that share a prompt always land in the same partition. It was
not chosen by hand, so the holdout contains a mix of the
same file kinds: 3 tests, 3 fixes, 2 refactors, 5 docs, 1 CI, and 1 chore.

## Training

Three runs were needed. The first two showed real defects, and the fixes are
kept in the product.

| run | epochs | window | optimizer steps | final loss | match | format |
|---|---:|---:|---:|---:|---:|---:|
| `run-20261212T161342-16b202` | 2 | 768 | 16 | 1.254 | 0.272 | 0.733 |
| `run-20261212T164658-923f33` | 8 | 768 | 64 | 0.184 | 0.328 | 0.800 |
| `run-20261213T075346-4be733` | 8 | 1024 | 64 | 0.177 | 0.350 | 1.000 |

Training time was 529 s, 2,208 s, and 2,465 s respectively.

Two fixes came out of these runs:

1. The trainer used to keep the **tail** of a long prompt while generation kept
   the **head**. On a long diff that taught the model to continue a code hunk
   instead of writing a message. The trainer now keeps the head, matching
   inference, and `tests/test_trainer.py` pins the behavior.
2. The first two runs used a 768-token window. Long diffs were cut mid-hunk,
   and the student still continued them as code. At 1024 tokens the full diff
   fits, and format went from 0.800 to 1.000.

`fit.frontier` was disabled for this corpus. With only 60 training rows, the
frontier check would sample the base on every row and drop the ones it already
answers well; that is not useful at this size. The default stays enabled for
larger captured corpora.

## What the student wrote

The worst three holdout messages are all valid conventional commits with a
different wording than the teacher's:

| expected | generated | match |
|---|---|---:|
| `test: cover bytes basic auth credentials` | `test: fix a bytes-credential encoding bug` | 0.196 |
| `docs: correct Daniel Greenfeld's name` | `docs: point out the new review thread` | 0.220 |
| `test: drop obsolete requests.packages alias checks` | `test: fix Retry imports` | 0.273 |

The first one is a terse but accurate description of the same test change. The
second one misreads a one-letter name correction as a documentation change. The
third one is a reasonable summary of the edited import.

## Why the gate rejected it

The gate compares the generated message to one teacher reference with a mix of
sequence similarity and token F1. That metric rewards copying the teacher's
wording, not just writing a correct message.

Two measurements make the gap clear:

- The **original human commit message** for each holdout diff scores **0.208**
  on average against the assistant's reference (median 0.216, max 0.380).
- A message that copies the teacher's subject line exactly and omits the body
  still scores only **0.548** on average, because the bodies carry most of the
  reference tokens.

The student scored **0.350**, so it is already more similar to the teacher than
an independent human label, and +0.148 better than the untrained base. But it
cannot reach 0.550 without reproducing the teacher's exact phrasing on unseen
diffs. A 0.5B model trained on 60 examples will paraphrase; that is what it did.

This is the gate doing its job. The threshold is deliberately conservative and
was not lowered to force an adoption.

## Not done

- No adapter was adopted; the commit hook was not installed.
- No live gateway capture was used for this corpus.
- No claims are made about larger models, other languages, or other chores.
- The temporary extraction and seeding scripts are not shipped. The corpus is
  reproducible from the public repository, but this document records only the
  selection rules, not a frozen copy of every diff.
- The original `requests` commit subjects are not the training labels. The
  teacher labels are the assistant's own.

## Reproduce

```powershell
# after seeding the 75 captures into your TUTEE_HOME
.\tutee.ps1 report
.\tutee.ps1 train commit-message --dry-run
.\tutee.ps1 train commit-message --no-frontier
.\tutee.ps1 grade <run-id>
```

The dry run selected 60 training rows and 15 holdout rows. The first real run
used the default 768 window; the 1024 run is the result above.

## Next options

1. Keep the 0.55 gate and publish this as a negative first run.
2. Calibrate the gate per chore, using measured human-paraphrase and
   subject-only baselines instead of one global number.
3. Train a larger student on a larger corpus for free-form chores.
4. Add multi-reference grading so several valid messages count, instead of one.

Option 1 is the honest default. Options 2 and 4 change the product's acceptance
policy and should be explicit decisions, not quiet threshold edits.
