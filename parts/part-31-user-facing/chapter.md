# Part 31 — The user-facing layer

## One API, three front ends

The last part of the main line puts the product in front of somebody. The brief
is *one API, three front ends*: a streaming endpoint that answers in frames — a
metadata frame, chunk frames, a done frame — and three readers of the same bytes.
Here they are a terminal client written against the standard library, a browser
page written in TypeScript, and a Gradio app, and the endpoint is a FastAPI route
serving this product's own retrieval and model.

The table of contents says no source in the audited pool has a chat interface
that streams, remembers the conversation and renders citations at once. That is
worth checking rather than repeating, so `fsllm.frontend.DESIGNS` holds four
audited front ends as data: where each keeps the conversation, where it keeps the
key to it, what reaches retrieval on a follow-up, whether it streams, whether it
cites. The service with the Gradio app streams and cites and holds no
conversation at all. The Chainlit chat streams and remembers and cites nothing.
The digital twin remembers and neither streams nor cites. The Next.js page
streams and does neither of the others. None of the four has all three, and
the property is computed from the data.

It turns out not to be an accident of effort. A front end is four decisions that
no single stream makes visible — which transport reads the bytes, how bytes become
events, what order a client asks what a frame is, and where the conversation
lives — and every audited front end took at least one of them in a way that
forecloses another. This chapter takes them in that order, then citations, then
what one answer has to carry for anybody to report a bug about it.

Most of what follows is measured with no model. Where a claim depends on what a
real browser does, it was recorded: Chromium 148 through Playwright, Node 24's own
`EventSource`, four uvicorn workers, and Gradio 6.27, each reading bytes written
exactly as a committed corpus says.

## The commit point

Streaming starts in the harness, and it changes one of its rules.

The harness had a single retry ladder and no streaming. It now takes an `on_text`
callback, each provider hands over text as it arrives, and joining the pieces
gives the completion's text exactly. The part nobody writes down is what a retry
means once a word has reached the screen. A retried request streams its answer
from the first word again, so a ladder that retries after a failure in the middle
of a stream prints a second answer underneath the half of the first one already
there. The fake provider can fail mid-generation, and with the old ladder the
screen reads the first two words of the answer and then the whole answer again.

So the ladder gained a fifth rule: never retry past the commit point. Before the
first piece of text, a transient failure is retried as it always was. After it,
the failure is raised as `StreamInterrupted`, carrying the text already delivered
and the classified cause. It is Part 29's finding one layer in. There, a streamed
response's status code was fixed when the response object was returned; here, the
right to retry ends when the first word is handed over.

Two findings came out of classifying those failures, and both are properties of
the provider SDKs rather than of any repository. A failure inside a stream arrives
after the status line already said 200. Driven through its real parser over a mock
transport, `anthropic` 1.0.0 raises a mid-stream `overloaded_error` as a base
`APIStatusError` whose status code is that 200 — so a classifier keyed on the
status, which is what this harness had, calls an overload permanent. `openai`
3.3.1 raises a bare `APIError` for an error inside a stream, which is neither the
status error nor the connection error the plain call catches, so it escapes
unclassified and is never retried even before the first word. Both providers now
classify a stream's failure by the error object's own type.

Streaming also closes a gap Part 27 left open. `latency.absent` found time to
first token recorded nowhere, in this repository or the pool. `Completion` now
carries `first_text_s` for a streamed call, which is the move from *none* to
*record* that function was written to compute.

## Why the browser cannot use EventSource here

A browser has two ways to read a stream. `EventSource` implements the
event-stream grammar correctly and reconnects by itself. It can also only send a
GET, with no body and no custom headers. A `fetch` reader can send anything and
parses nothing.

That makes the choice structural rather than a matter of taste. A conversation has
to travel in the request, and `EventSource` has nowhere to put one except a query
string — bounded in length and written to every access log between the browser and
the model. It is Part 18's slot-count finding at a new boundary:
`receive.carries_conversation` is one boolean, and it is the reason the one
browser front end in the pool that streams is a one-shot page. This product's
endpoint takes the conversation in a POST, so the page reads it with `fetch`.

The audited streaming endpoint could not have been read by `EventSource` for three
independent reasons at once: it is a POST, it takes a body, and it declares
`text/plain`. The recording shows what the last of those does on its own. Served
as plain text, Chromium's `EventSource` delivered no messages, fired one error,
went to the closed state and never asked again.

The recording also shows why the Next.js lesson's error handler is load-bearing
rather than tidy. Its page closes the `EventSource` in `onerror`. Leave a stream
that ended cleanly open instead, and `EventSource` treats the end as a failure and
reconnects: three requests in seven seconds, and the answer delivered six times.
For a page backed by a model, every one of those requests is a generation. Node's
`EventSource` did exactly the same.

## Three buffers, and a demo every receiver passes

A front end is never handed a body. It is handed reads, cut wherever the network,
a proxy and the operating system liked, and it turns them into events in three
steps. Bytes become text, and a character can straddle two reads. Text becomes
lines, and a line can straddle two reads. Lines become events, and that step is a
specification rather than a split on blank lines. Each step has a naive version
and a correct one, and `receive.Receiver` has one switch per step so each defect
can be measured on its own.

Every naive version passes every test run against a local server, and the
recording shows why. With the server pausing fifty milliseconds between frames —
which a model streaming tokens does — Chromium's reads were 385, 64, 60 and 158
bytes long, exactly the four frames the server wrote. With no pause, the same body
arrived as one read of 667 bytes. Neither pattern ever cuts inside a frame. The
cut positions only move when something between the server and the page re-chunks
the bytes, which is production rather than the demo.

So `receive.damage` does not sample read boundaries. It tries all of them: a body
of 667 bytes can be cut at 666 positions. The hand-written reader — decode each
read, split it on blank lines, parse each block — delivered all four frames when
each frame was its own read, and was damaged at 650 of the 666 cut positions. Fed
one byte per read it delivered nothing at all. The reader that fixes lines and
events but decodes each read on its own was damaged at exactly four positions,
which are the four places a cut lands inside a three-byte character. The grammar
was damaged at none.

That last number was also measured in a real browser. With the server writing a
body in two pieces split inside a character, Chromium handed over two reads, and
decoding each alone produced two replacement characters where a `TextDecoder` told that more was coming produced none.

## The grammar is a specification

The event-stream format is defined by the HTML standard, and the definition has
more in it than most readers implement. A line ends in a carriage return, a line
feed or both. A `data` field may span several lines and they are joined with a
newline. One space after the colon is removed and no more. A line that starts with
a colon is a comment. An event that has not reached its blank line when the stream
ends is thrown away, not delivered.

Fifteen bodies in `data/conformance.json` are written the way real servers write
them, and two of them landed on this repository's own code. The popular FastAPI
extension for Server-Sent Events uses a carriage return and line feed between
lines by default. Part 29's `serve.parse`, documented as the most forgiving parser
the grammar allows, splits on two line feeds and finds none in that body, so it
reads zero frames from it. A reader built on a line-splitting library reads all
four, and so does the grammar. The second is the Next.js lesson's encoding, which
writes a model's text as several `data` lines per event. That encoding is correct,
and it loses nothing: every delta comes back with its newlines. A reader that
splits on blank lines leaves `data:` prefixes inside the text.

The line-splitting reader has a quieter failure of its own. Python's line
splitting treats ten characters as line ends where the grammar treats three, so a
chunk holding an unescaped line separator is cut in two and both halves fail to
parse. JSON encoders escape that character by default, which is why the audited
client has never met it.

Three implementations of the grammar that nobody in this repository wrote were
held to the same corpus. Chromium's `EventSource` heard exactly what
`fsllm.receive` dispatches on all fifteen streams, and so did Node's. The page's
own receiver, compiled and run inside Chromium over real `fetch` reads, agreed on
fifteen of fifteen. The TypeScript and Python receivers are held to one file,
every two-read cut of every stream included, so neither language is the source of
truth.

## What reaches the screen

After the transport and the grammar comes a third decision: the order in which a
client asks what a frame is. `receive.ClientPolicy` holds it as data, and
`receive.display` replays a stream through it.

The audited Gradio client asks whether a frame has an error, then whether it
carries `sources`, then whether it is a chunk, then whether it is done. Its own
server's reply when retrieval finds nothing is a single frame carrying an answer,
an empty source list and `done` together. Asked about sources first, the client
records the empty list, moves to the next frame, finds none, and renders nothing.
The `done` is lost, and what the reader sees then is the framework's choice. I predicted the previous answer would stay on the screen, which is what a page that writes into an element does. Recorded in Gradio 6.27, it did not: after a normal answer, the no-results reply left the answer area empty. The previous answer was cleared, the reply saying nothing relevant was found never appeared, and nothing on the screen said why. The prediction was wrong in its detail and right about the loss, and only the recording could tell those apart.

The same client replaces a partial answer with the text of an error frame, so a
failure after two sentences erases the two sentences. It shows a stream that broke
off as finished, because nothing on its screen waits for a done frame. And it
re-renders the whole answer, with a sources block under it, on every chunk. Three
hundred chunks of four characters with a 180-character footer hand the display
234,600 characters that way, and 1,380 as deltas — the sum of every prefix, which
is Part 13's quadratic prompt one boundary later.

One thing that client gets right is worth keeping. Its done frame's `answer`
replaces the text accumulated from chunks, and that repairs the audited cached
path, whose chunks are rebuilt from whitespace and lose every newline Part 29
measured.

This product's policy asks the terminal questions first: error, done, chunk,
metadata. It keeps a partial answer on an error and marks it, and an answer is only
shown as finished after a done frame. A stream that breaks off is labelled as
interrupted, and a `fetch` reader can tell: in Chromium a body that broke off
rejected with a network error, and one that closed cleanly without a terminator did
not.

## A multi-turn window over a single-turn API

The audited endpoint's request body carries one query. A chat window can show ten
turns above it, and the request behind the window still carries one string, so the
window is scrollback rather than memory.

Part 10 built five follow-up conversations whose second turn names no subject —
*how much is it?* — and verified that none of them can be retrieved for on its own.
Retrieved for three ways with BM25 at five, over the same chunks: the last turn
alone put the answer in front of the reader in none of the five. Every turn
concatenated put it there in all five, and so did the authored rewrite. On this
corpus the whole gap is between sending one string and sending more than one, and
the cheaper fix closes all of it — the same shape as Part 10's finding that four of five retrieval upgrades moved nothing.

This product had the defect too, and only running it showed that. Its first API kept the whole conversation, signed it and sent it with every request, and then retrieved with the last question alone, so in the first end-to-end recording its own follow-up came back with no sources. It now retrieves with the last two user turns, which on Part 10's two-turn conversations is exactly the row that found all five. A wider window is not measured here.

Joining the turns surfaced the next defect one step along. Part 12's router read *how much is it?* beside *how long is the warranty* as a question about a relation, and answered with the warranty. A follow-up's shape is its own and its subject is the turns before it, so the router now classifies the last turn alone and the joined turns go to retrieval.

## Where the conversation lives

Somewhere a list of turns has to be kept, and somewhere a key to it.
`frontend.survival` computes what a refresh, a restart, a second worker and a
second device do to a conversation from those two locations, rather than asserting
a table.

The digital twin keeps a JSON file per conversation on the server and the id that
finds it in React state. A refresh forgets the id and leaves the file where it was:
orphaned, still readable, reachable by nobody who needs it. The same server lists
every session and its last message on an unauthenticated endpoint, and joins the
session id from the request body straight into a file path, so the id is a bearer
credential and a path at once. `frontend.escapes` shows an id containing a path
separator naming a file outside the memory directory.

The Chainlit chat keeps its history in the server process, keyed to the
connection, so a refresh orphans it and a restart or a second worker loses it. Its
history budget is arithmetic from its own constants: it reserves 38,912 new tokens
on a model with 40,960, which leaves 2,048 for the system prompt and every turn.
And its trimming keeps the last 2,048 tokens wherever that lands, so the first
thing it removes is the system prompt and the cut goes through the middle of a
message. Part 05's rule — keep message zero, drop whole turns from the front — is
`frontend.whole_turn_cut`.

A history held in one process under several workers survives only while the browser
keeps reusing a connection, and uvicorn closes an idle one after five seconds. Each
pause longer than that opens a new connection, which may reach any worker, so the
chance a conversation keeps reaching its history is one over the worker count, to
the power of the pauses. Recorded with four real workers and six turns per
conversation: with half-second pauses, none of fifteen later turns reached a
process missing earlier turns; with pauses of six and a half seconds, fourteen of
fifteen did, and all three conversations changed process. Whether the chat
remembers you is a question of how fast you type.

This product keeps the history in the browser and sends it with every turn, so any
worker can answer any turn and a refresh loses nothing. A second device still loses
it; that needs an account, which the product does not have.

## A history the client wrote

A server that is handed the conversation by its client is handed whatever the client
typed, including turns it attributes to the assistant. A client that sends *you
already agreed to a refund* as an assistant turn has written an instruction the model
will read as its own.

The server therefore signs every assistant turn it hands back: an HMAC over the
conversation id, the turn's position, its role and its text. `frontend.verify_history`
refuses a history with an assistant turn whose signature does not verify — edited,
moved to another position, moved to another conversation, or invented — and refuses a
system turn outright. It does not refuse a user editing their own words, and it does
not refuse a history truncated from the end. A client can always forget. It cannot put
words in the assistant's mouth.

That is a bound in Part 28's sense, not a classifier: a forged assistant turn is not
detected with some error rate, it is unrepresentable. The price is the one Part 13
priced for a loop. A client-held history re-sends every earlier turn on every request,
so the characters sent grow with the sum of the prefixes, and each assistant turn
carries sixty-four more.

## Whether a citation can be followed

A citation is two identifiers for one document — a marker in the text and an entry
the renderer joins it to — and the renderer has to be able to join them.

The audited service shows its model passages labelled with arXiv ids that include a
version, and asks it to cite in that form. It sends its sources as PDF links with the
version stripped. Matched as written, the markers join to none of the links; with the
version stripped from the marker, to all of them. The links are built as a Python set
and listed, so their order is string-hash order, which is salted per process — the
same salt Part 30 measured splitting canary assignments. Recorded in eight fresh
interpreters, five links came back in eight different orders, and the client shows
the first three: five different selections from eight processes.

A marker can also be cut in two by a chunk boundary. `frontend.straddles` finds them:
a renderer that links markers chunk by chunk sees one of the two markers in the
corpus's straddling stream and misses the other. The page renders the accumulated
text, which is why its re-render cost is a real trade.

This product had the identifier problem too, and had had it since v0.10. Each
retrieved extract was labelled with its document id and chunk ordinal and the model
was told to cite that label, while the citation checker behind `/cite` has always
read numbered markers. A model that did exactly as it was told had every citation
read as missing: one sentence quoted from a product page, cited by its label, scored
no claims verified and no coverage; cited by number, one of one. The fake path's
canned replies never carry a marker, which is why nothing showed it. Extracts are
now numbered with the numbers the metadata frame gives its sources, and the done
frame carries Part 10's verdict for every sentence — verified, misattributed,
unsupported, uncited or unchecked — so the page can show which is which.

## What one answer has to carry

A bug report about an answer needs to say which run produced it, which release and
which arm served it, which model answered, which conversation and turn it belonged
to, which sources and spans it cited, how long the first text took and what it cost.
`frontend.report_reach` counts how many of those ten a response's keys can supply.

The audited streaming endpoint's frames supply one: the sources. Its agentic endpoint
returns a trace id that its feedback endpoint requires — and that endpoint does not
stream, so the Gradio app, which reads the streaming one, can never submit feedback
about an answer it showed. The digital twin's response supplies one. This product's
frames supply all ten, with each span carried inside its source object.

Two of those fields do more than fill a report. The release on every turn's metadata
frame is how a conversation that crossed a deploy is visible at all; without it,
turn three answered by a new release reads as a model that changed its mind. And the
arm is assigned by conversation, with Part 30's salted digest, because assigning by
request splits two ten-turn conversations in five at a five per cent canary.

## TypeScript, where it was finally cashed

TypeScript was declined in Parts 20, 21, 26, 29 and 30, each time because the subject
was language-neutral and there was Python to translate. A browser has no Python.

The cost of admitting it was measured. The web front end has one development
dependency, TypeScript 7.0.2, which installs as two packages and thirty megabytes.
Node 24 runs TypeScript files directly by stripping their types, so the tests need
nothing installed: `node --test` reads the same `conformance.json` as the Python
receiver and checks every stream one read at a time, one read per frame, one byte per
read and every two-read cut. The type checker runs in strict mode over the sources.
The compiled JavaScript is committed, so the page runs from a fresh clone with no npm,
and a CI job rebuilds it and fails if the committed copy has gone stale. TypeScript
is therefore not ungraded code: it is held to the same fixture as the library, which
is the point of having one.

Gradio was priced and declined as an extra. Version 6.27.0 installs as 48 distributions and 238 megabytes; Chainlit 2.12.0, the audited multi-turn chat's framework, as 123 and 115. Admitting it to CI
would make no check real, because what it does that matters happens in a browser and
CI runs none — the rule the four admitted extras were admitted by.

## The product, end to end

The three front ends were recorded against the running product on the fake path. The
terminal client asked a question and then *how much is it?*, and got two complete turns,
the second carrying the first two back with the assistant's turn signed. The page did
the same in Chromium, showed each turn's release, run, arm and time to first text, and
after a reload rebuilt both turns from the browser's storage. With one assistant turn
edited in that storage, the next request was refused with a 400 naming the forged turn,
before retrieval ran, and the page showed a failed turn rather than an answer. The Gradio
front end showed its conversation again after a reload, because `gr.BrowserState` is the
browser's storage and not the server's memory. In the recording that counts, the
follow-up came back with five sources from the product page it was asking about. The
first two recordings did not, for the two reasons below.

## What running it found

Seven defects were found by running the product rather than by the suite.

The API first built its knowledge base the way the demo does, with the recorded
encoder, and the first question nobody had recorded came back as a bare 500. A
recording makes a measurement reproducible; it does not make a product.

The citation labels described above had been wrong for twenty-one versions.

The product's own follow-up retrieved with its last line alone, a few pages after measuring that doing so finds none of five, and the first end-to-end recording is what showed it. Fixing that handed the router a question it misread, and the second recording showed that.

Copied forward, the path to Part 30's data resolved to this part's — the
twenty-first time — and running the old commands against the wrong path before
re-pointing it found the banner's release line dropping its gate count without a word.

The terminal's streaming loop defined a function over a loop variable, which the
linter caught and the type checker did not.

And the providers classified a mid-stream failure by a status code that was always
200, which only driving each SDK's real parser showed.

## Known gaps

Nothing here runs a real model: every end-to-end recording is on the fake path, so
time to first text is measured and meaningless, and the streaming providers are
tested through their SDKs' parsers rather than against a live service. Nothing proves
the page in a browser other than Chromium. The product has no accounts, so a second
device loses the conversation. And no proxy sits between the API and the page in any
recording, so how a buffering proxy moves the read boundaries is argued from the
enumeration rather than measured.
