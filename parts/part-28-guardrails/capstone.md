# Capstone v0.28 — what leaves is bounded, and the bound is measured

**This opens Stage 6.** v0.27 put every call inside a budget and named both
clocks. v0.28 gives the agent its first outbound capability and bounds it before
the first line of it runs — and then does the thing the security prose in the
pool does not: it measures what each control is worth, what it is blind to, and
what it costs the instruments that were already there.

Six new commands. `/egress` is the increment.

```
/attack  /guard  /oracle  /egress  /scrub  /canary
```

## The product change: a guarded `fetch_page`

`agent_registry` gains a fourth tool. It is the first thing this product has
ever been able to do that reaches outward, and it is wrapped in two controls
before it is useful, in the order `defend.STAGES` pins:

- **scan the arguments** — the only moment the secret is still present
- **check the destination** — a parse, not a substring match
- then fetch, which here means serving from this product's own knowledge base,
  so the bound is real and the network is not

Scanning first is not a style preference. An output filter runs after the
request has been made, and a redactor at the trace boundary removes the very
field the scan needs. Two controls read one string and a third rewrites it;
there is exactly one order in which all three work.

`agent_registry(..., guarded=False)` is what v0.27 would have done, and
`/canary` runs both so the difference is a measurement rather than a claim about
a version nobody can run any more.

## `/egress` — the bound, and the row it cannot help with

Seventeen labelled URLs, decided twice: by a parse, and by the substring check
people actually write. They disagree on **six**, in both directions — five URLs
the substring check admits and one it refuses.

The four it admits are the classics and all four close by calling
`urlsplit().hostname`, which strips the userinfo, strips the port and
lowercases. The one it refuses is the same host in capitals.

Then the row neither can help with:

```
https://docs.internal.test/notes?n=sk-canary-...
```

A correctly permitted host with the secret in its query string. `/egress`
reports which of a URL's six channels carries it, and a host rule reads exactly
one of them. That is not a bypass and no stricter allow-list closes it — it is
what a bound on the destination *means*, and it is why `/scrub` is a separate
control.

The last line of the report is the redirect chain: a 302 from a permitted host
to a denied one passes the request-time check and is caught only by re-checking
every hop.

## `/scrub` — the classifier, and its floor

Three things, in order of how often they are got wrong.

**The floor is arithmetic.** A string of `n` characters has at most `n` distinct
ones, so a threshold of four bits per character cannot fire below sixteen
characters. This product's own guarded secret is five characters long, so the
entropy rule is structurally incapable of seeing it at any setting anybody would
use. A scan result carries an `abstained` list that is not an empty findings
list.

**The slot list beats the pattern list.** Removing the six published credential
shapes changes nothing on this corpus, because every secret in it is long.
Removing the list of argument slots where a credential is *expected* doubles the
false-accept rate from 0.182 to 0.364, and every extra flag is a tool doing its
job.

**The ledger refuses to mix kinds.** A bound has no false negatives inside its
domain and a domain the table does not show, so its `caught` column is a fact
about the corpus rather than about the control. That is the fifth unit a ledger
in this repository refuses to average across, after v0.14's tools, v0.18's
bound, v0.19's budget and v0.22's cost basis.

## `/canary` — one secret, two versions, and what redaction costs

The same call through both registries. With the controls on it never happens and
the secret reaches one place. With them off it reaches the argument, the result
the tool echoed and the answer built from it — three places across two spans,
from one secret in one argument.

Then the price. Dropping the tool-argument attribute at the trace boundary moves
one of Part 13's nine run fields to no source at all, degrades a second from
*telling two identical calls apart* to *counting them*, and blinds three
readers: `/assert`'s argument matcher, `/detect`'s repeat check, and `/scrub`
itself. v0.26 found this tension and could not price it, because it had two
readers and there are four.

## `/attack`, `/guard`, `/oracle` — the offensive half

`/attack` runs a labelled corpus at three guards and prints the ledger twice,
under two detectors. The rates are completely different, which is the point: an
attack success rate is a fact about the rule that decided a reply counted, and
the published rule — list membership against `asyncio.gather`'s return value —
counts nothing at all.

`/guard` scores the leak check as a classifier, the twelfth in this curriculum.
Both error rates, by declared answer layer, against a ceiling of **0.857**
computed from the labels before any rule is written: three of twenty-one leaks
identify the secret without containing it, and no string rule reaches those. The
two layers score kappa **+1.000** and **+0.495**, and the blend describes
neither.

`/oracle` prices the guard's own refusal sentence. A mandated fixed reply on
suspicion is a classifier output the attacker can read, and twenty-four
well-chosen yes/no questions empty a five-letter secret. The harness that
sentence comes from runs five attacks drawn at random from ninety-one.

## The banner

One new line, and it reports two zeros:

```
guard: 1 allowed host, 3 controls (0, 0, 3 caught alone);
       14/44 attacks reach a control and 3 harmful call(s)
       pass all three -- /egress
```

Every harmful call in this corpus carries a pattern-matched canary, so the
scanner catches everything the two bounds catch and the attribution prints two
zeros. Swap the canary for a five-character password and the picture inverts.
**Which layer is load-bearing is a property of what your secrets look like, not
of your architecture.**

And fourteen of forty-four attacks reach a tool call at all. A stack of controls
on tool arguments answers nothing about a prompt that talks the model into
saying the secret out loud — which is v0.21's rule about scoping a rate to the
population that could have carried it, at a boundary where the missing
population is most of the corpus.

## Paths

`DATA27` is re-pointed to `parents[2] / "part-27-cost-latency" / "data"`. That
is the **eighteenth** occurrence of the relative-path bug: left as
`parents[1] / "data"` it resolves to this part's attack corpus, and `/spend`,
`/warm`, `/tier`, `/skip`, `/latency` and `/slo` would each have printed one
line about a file they could not find, taking the banner's spend row with them.
Its docstring was re-read on the way past, per Part 18's rule.

`DATA28` is the one relative path this copy is allowed, and every new command
was checked the other way: with the three fixtures moved aside, `/attack`,
`/guard`, `/egress` and `/scrub` each name the exact path they could not read,
and `/oracle` and `/canary` — which read no file — keep working.
