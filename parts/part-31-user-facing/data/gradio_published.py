"""The audited Gradio client, adapted only as far as a recording needs.

Adapted from ``jamwithai/production-agentic-rag-course`` (MIT, (c) 2025 Jam With AI),
``src/gradio_app.py`` at commit 424a0eb. What changed, and nothing else:

* the API base URL is a command-line argument, pointed at ``streamserver.py``;
* the advanced options, examples, categories and footer are removed;
* return annotations are added, for this repository's linter;
* the answer component carries ``elem_id="answer"`` and the question box and button
  carry ids, so a browser can find them.

``stream_response``'s dispatch is kept line for line -- error, then ``sources``, then
``chunk``, then ``done`` -- because that order is the thing being recorded. Run by
``measure.py`` in a throwaway environment::

    <venv>/bin/python gradio_published.py --api http://127.0.0.1:PORT/jam --port 7862
"""

import argparse
import json
from collections.abc import AsyncIterator

import gradio as gr
import httpx

API_BASE_URL = "http://localhost:8000/api/v1"
DEFAULT_MODEL = "llama3.2:1b"


async def stream_response(
    query: str, top_k: int = 3, use_hybrid: bool = True
) -> AsyncIterator[str]:
    """Stream response from the RAG API"""
    if not query.strip():
        yield "Please enter a question."
        return

    payload = {
        "query": query,
        "top_k": top_k,
        "use_hybrid": use_hybrid,
        "model": DEFAULT_MODEL,
        "categories": None,
    }

    try:
        url = f"{API_BASE_URL}/stream"
        async with httpx.AsyncClient(timeout=60.0) as client:  # noqa: SIM117 -- as published
            async with client.stream(
                "POST", url, json=payload, headers={"Accept": "text/plain"}
            ) as response:
                if response.status_code != 200:
                    yield f"Error: API returned status {response.status_code}"
                    return

                current_answer = ""
                sources = []
                chunks_used = 0
                search_mode = ""

                async for line in response.aiter_lines():
                    if line.startswith("data: "):
                        data_str = line[6:]
                        try:
                            data = json.loads(data_str)

                            if "error" in data:
                                yield f"Error: {data['error']}"
                                return

                            if "sources" in data:
                                sources = data["sources"]
                                chunks_used = data.get("chunks_used", 0)
                                search_mode = data.get("search_mode", "unknown")
                                continue

                            if "chunk" in data:
                                current_answer += data["chunk"]
                                formatted_response = current_answer
                                if sources or chunks_used:
                                    formatted_response += "\n\n**Search Info:**\n"
                                    formatted_response += f"- Mode: {search_mode}\n"
                                    formatted_response += f"- Chunks used: {chunks_used}\n"
                                    if sources:
                                        formatted_response += f"- Sources: {len(sources)} papers\n"
                                        for i, source in enumerate(sources[:3], 1):
                                            formatted_response += (
                                                f"  {i}. [{source.split('/')[-1]}]({source})\n"
                                            )
                                        if len(sources) > 3:
                                            formatted_response += (
                                                f"  ... and {len(sources) - 3} more\n"
                                            )
                                yield formatted_response

                            if data.get("done", False):
                                final_answer = data.get("answer", current_answer)
                                if final_answer != current_answer:
                                    current_answer = final_answer
                                formatted_response = current_answer
                                if sources or chunks_used:
                                    formatted_response += "\n\n**Search Info:**\n"
                                    formatted_response += f"- Mode: {search_mode}\n"
                                    formatted_response += f"- Chunks used: {chunks_used}\n"
                                    if sources:
                                        formatted_response += f"- Sources: {len(sources)} papers\n"
                                        for i, source in enumerate(sources[:3], 1):
                                            formatted_response += (
                                                f"  {i}. [{source.split('/')[-1]}]({source})\n"
                                            )
                                        if len(sources) > 3:
                                            formatted_response += (
                                                f"  ... and {len(sources) - 3} more\n"
                                            )
                                yield formatted_response
                                break

                        except json.JSONDecodeError:
                            continue

    except httpx.RequestError as e:
        yield f"Connection error: {e!s}\nMake sure the API server is running at {API_BASE_URL}"
    except Exception as e:
        yield f"Unexpected error: {e!s}"


def create_gradio_interface() -> gr.Blocks:
    with gr.Blocks(title="the audited client") as interface:
        query_input = gr.Textbox(label="Your Question", lines=2, elem_id="question")
        submit_btn = gr.Button("Ask Question", variant="primary", elem_id="ask")
        response_output = gr.Markdown(value="Ask a question to get started!", elem_id="answer")
        submit_btn.click(fn=stream_response, inputs=[query_input], outputs=[response_output])
    return interface


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", required=True)
    parser.add_argument("--port", type=int, default=7862)
    args = parser.parse_args()
    API_BASE_URL = args.api
    create_gradio_interface().launch(server_name="127.0.0.1", server_port=args.port, quiet=True)
