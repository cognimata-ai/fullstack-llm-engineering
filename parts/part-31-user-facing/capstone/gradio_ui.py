"""The framework front end: Gradio, reading the same stream.

Run the API, then::

    uv run --with gradio python parts/part-31-user-facing/capstone/gradio_ui.py

Gradio is neither a dependency nor an extra. Priced in Part 31's REFERENCES.md --
48 distributions and 238 MB for 6.27.0, pandas and numpy included -- and declined on
the rule the four admitted extras were admitted by: installing it in CI would make
no check real, because what it does that matters happens in a browser, and CI runs
none.

Two choices here are the part's findings applied.

**The history lives in** ``gr.BrowserState`` -- the browser's local storage -- and
not in ``gr.State``, which is server memory keyed to the page session. The second is
the ``rasbt-chainlit`` row of :func:`fsllm.frontend.survival`: orphaned by a refresh,
lost by a restart or a second worker.

**Frames go through this product's dispatch** (:data:`fsllm.receive.POLICIES`), not
the audited client's. That client asks whether a frame carries ``sources`` before it
asks whether the frame is done, so the done frame of its own server's no-results reply is lost and the reply never reaches the screen.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import gradio as gr

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from terminal import DEFAULT_URL, ENDINGS, Stream, open_stream, sources_of  # noqa: E402

from fsllm.frontend import resolve  # noqa: E402
from fsllm.receive import POLICIES, display  # noqa: E402

EMPTY: dict[str, Any] = {"conversation_id": None, "history": [], "messages": []}


def render(stream: Stream) -> str:
    """The assistant's message: the answer, the sources it can cite, and how it ended."""
    shown = display(stream.frames, POLICIES["this-product"])
    sources = sources_of(stream.frames)
    lines = [shown.text or "..."]
    if sources:
        lines.append("")
        lines.extend(f"[{s.n}] {s.title} `{s.doc_id}:{s.start}-{s.end}`" for s in sources)
    dangling = resolve(shown.text, sources).dangling
    if dangling:
        lines.append("")
        lines.append(
            "cites sources the server never sent: " + ", ".join(f"[{m.value}]" for m in dangling)
        )
    if stream.status and stream.status != 200:
        lines.append(f"\n*HTTP {stream.status}: {stream.error}*")
    return "\n".join(lines)


def build(api_url: str) -> gr.Blocks:
    with gr.Blocks(title="fsllm v0.31") as page:
        gr.Markdown("# Ask the knowledge base\nThe same stream the page and the terminal read.")
        chat = gr.Chatbot(label="Conversation", height=480, elem_id="chat")
        saved = gr.BrowserState(EMPTY, storage_key="fsllm-gradio-conversation")
        question = gr.Textbox(
            label="Question",
            placeholder="How much is the Northgate HDMI Cable 5m?",
            elem_id="question",
        )
        reset = gr.Button("New conversation", elem_id="reset")

        def respond(
            text: str, messages: list[dict[str, Any]], state: dict[str, Any]
        ) -> Iterator[tuple[list[dict[str, Any]], dict[str, Any], str]]:
            text = text.strip()
            if not text:
                yield messages, state, ""
                return
            messages = [
                *messages,
                {"role": "user", "content": text},
                {"role": "assistant", "content": "..."},
            ]
            yield messages, state, ""
            body = {
                "conversation_id": state.get("conversation_id"),
                "question": text,
                "history": state.get("history", []),
            }
            stream = Stream()
            for _ in open_stream(api_url, body, stream):
                messages[-1] = {"role": "assistant", "content": render(stream)}
                yield messages, state, ""
            shown = display(stream.frames, POLICIES["this-product"])
            content = render(stream)
            if ENDINGS.get(shown.state) and not (stream.status and stream.status != 200):
                content += f"\n\n*{ENDINGS[shown.state]}*"
            messages[-1] = {"role": "assistant", "content": content}
            new_state = dict(state)
            for item in stream.frames:
                if item.kind == "metadata" and item.data.get("conversation_id"):
                    new_state["conversation_id"] = item.data["conversation_id"]
                if item.kind == "done" and isinstance(item.data.get("history"), list):
                    new_state["history"] = item.data["history"]
            new_state["messages"] = messages
            yield messages, new_state, ""

        question.submit(respond, [question, chat, saved], [chat, saved, question])
        reset.click(lambda: ([], dict(EMPTY)), None, [chat, saved])
        page.load(lambda state: state.get("messages", []), saved, chat)
    return page


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--api", default=DEFAULT_URL)
    parser.add_argument("--port", type=int, default=7861)
    args = parser.parse_args(argv)
    build(args.api).launch(server_name="127.0.0.1", server_port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
