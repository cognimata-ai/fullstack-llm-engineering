# Capstone v0.22 — it remembers, and the remembering is priced

Every version of this product since v0.1 has carried a `history` list and trimmed
it with Part 05's `fit()` every `TRIM_EVERY` turns. That is a memory policy. It
has never been named, never been compared against an alternative, and never been
priced. v0.22 does all three, and the answer is not the one the literature
implies.

Six commands, one banner line, no new dependency, and nothing here needs a model.

## What changed

**`/remember`** names the five working-memory policies — full buffer, sliding
window by messages, sliding window by tokens, keep-the-ends, rolling summary —
and the three stores, puts them behind one interface, and prices each from its
constructor against what a run actually spent:

```
policy             kind      order           writes predicted measured
full-buffer        working   T^2                 0      32636    32205
sliding-messages   working   T*w                 0      12572    12512
keep-ends          working   T*B                 0      13084    13587
rolling-summary    working   T*(k+s)            10       3649     3207
semantic           semantic  T*k                80+      5186     5031
```

The `+` is a **floor, not a count**. A semantic store runs one extraction per
turn unconditionally and then a contradiction check per near match, and how many
near matches there are is a property of what was said — so a store whose
maintenance depends on the conversation cannot be priced from its constructor.
That is the half nobody budgets for.

**`/retain`** is the ceiling, and it is set membership. A planted fact's answer is
in the assembled request or it is not; any measured recall above this line is a
leak. Only `keep-ends` protects turn zero, and **no audited source implements
it** — all four of theirs evict from the front, and turn zero is where a user says
who they are.

It also carries the finding that storing is not recalling. The episodic store is
the only arm besides the full buffer that still holds the courier the user later
changed, and at `k=2` it does not retrieve it: the episode carrying it ranks
*last* of three under both recency modes, because recency is three tenths of the
score and that episode is the oldest under any definition of old. At `k=3` — every
episode it has — its ceiling is 1.000 on 41% of the full buffer's tokens, and it
still costs **1.84x** as much.

**`/recall`** is the increment's centre and prices both ways:

```
policy              tokens possible realised  blocked  cached$   list$   ctrl$
full-buffer          32205    0.951    0.844   14/41    0.0449  0.1610  0.0449
sliding-messages     12512    0.155    0.000   41/41    0.0782  0.0626  0.0782
keep-ends            13587    0.237    0.000   41/41    0.0849  0.0679  0.0849
```

The full buffer sends **2.6x** the tokens of a sixteen-message window and costs
**1.74x less**. A prompt cache is a prefix match, so a policy that evicts from the
front has a prefix that moves on every turn — and every one of those arms realises
exactly **0.000** of a possible hit rate as high as 0.853, because the matched
prefix never clears Opus 5's 512-token floor. Below that floor a `cache_control`
marker is ignored with no error, so turning caching on for them costs 25% *more*
than leaving it off. v0.5 said a hit rate is not a saving; this is the same
arithmetic one level up.

`ctrl$` is prompt plus maintenance — what a memory policy decides. Output is 73%
of the total on every arm and no policy changes a token of it, so ranking on the
total compresses every difference between these nine by a factor of four.

`/recall --all` adds the ledger, the Pareto column and the grader's score.

**`/facts`** is the write side, against a baseline of **no memory policy at all**:

```
store              writes  prompt$  maint$   saved$  verdict
rolling-summary        10   0.0200  0.0203   0.0249  earns its keep
semantic               95   0.0314  0.0556   0.0135  does not pay
graph                  80   0.0087  0.0483   0.0362  does not pay
episodic-index           3   0.0767  0.0088  -0.0317  does not pay
```

Every source in the pool prices the read and none prices the write. The semantic
store spends more maintaining itself than its whole prompt bill comes to.
Comparing a store against a *window* rather than against the full buffer is how
all of these come to look like savings.

**`/forget`** prints every labelled contradiction with its recorded cosine and
which bucket the audited thresholds put it in. Six of twelve are **absorbed**:
called duplicates, never tested, and the stale fact's confidence goes *up* —
there is no path down in that design, so repetition is treated as evidence. And
the split is uncorrelated with the size of the conflict: a total reversal
("a height limit of 1.12 metres" against "no height limit") is tested at 0.828
and a one-digit standard swap is absorbed at 0.902. v0.12 recorded that a false
merge is worse than a missed merge and no retrieval metric can see it. In a
catalogue a false merge gives one cable two prices; in a conversation the
entities are people.

**`/episode`** prints the three closed episodes and then stores two unrelated ones
**at the same instant**:

```
index  episode 1 of 3: 0.500 -> 0.250 (moved)
time   episode 1 of 3: 0.966 -> 0.966 (stable)
```

No time has passed. A score that moves anyway is scoring the size of the store
and cannot be thresholded or compared across sessions — v0.8's rule about
per-query normalisation, one altitude up. The audited `Episode` carries two ISO
timestamps and its retrieval scorer reads neither.

## The banner line

```
memory: over 80 messages the full buffer sends 2.6x a window's tokens and
costs 1.74x less (41/41 of the window's calls are below the 512-token cache
floor).
```

On the banner rather than behind a command for the same reason v0.19's headroom
line and v0.21's ship line are: it is arithmetic, it costs nothing to compute, and
a team that has not seen it will bound its history to save money and spend more.

## What did not change

No retrieval, no reader, no tool, no router, no governor. `/regress` reports
exactly what it reported under v0.21 — v0.22 adds a way to price a memory policy
and alters nothing the retriever returns.

## The path rule, twelfth occurrence

`DATA21` was `parents[1] / "data"` in v0.21 and was correct there. Copied into
Part 22 it resolves to *this* part's conversation and probes, and v0.21's own
banner already swallows `OSError`/`KeyError` for the registry census — so
`/manifest` would have printed a plausible zero while `/select` raised on a
missing key. A guard that degrades gracefully turns a wrong path into no symptom
at all.

Re-reading that docstring on the way past, per Part 18's rule, turned up a second
defect: **v0.21's module docstring had no block for Part 21's own six commands.**
It carried v0.20's change list forward with the version number bumped and nothing
else. Both are fixed here, and `DATA22` is now the one relative path in the file.
