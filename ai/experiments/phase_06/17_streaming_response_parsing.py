"""
Experiment 17: Streaming UTF-8 & Partial-Chunk NDJSON/SSE Parsing

Concept:
Network frames can split a single JSON object OR even split a multi-byte UTF-8 emoji/currency sign.
Incremental UTF-8 decoding + newline framing prevents crashes and text corruption during streaming.
"""

import codecs
import json


def main() -> None:
    print("=== Experiment 17: Incremental UTF-8 & NDJSON Stream Parsing ===")
    raw_payload = '{"message":{"content":"Price: \u20ac50 \u2705"}}\n{"done":true}\n'.encode("utf-8")
    # Split mid-UTF-8 byte sequence deliberately
    chunks = [raw_payload[:28], raw_payload[28:35], raw_payload[35:]]
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    buf = ""
    parsed = []
    for ch in chunks:
        buf += decoder.decode(ch, final=False)
        while "\n" in buf:
            line, buf = buf.split("\n", 1)
            if line.strip():
                parsed.append(json.loads(line))
    buf += decoder.decode(b"", final=True)
    print("Parsed streamed frames cleanly:", parsed)


if __name__ == "__main__":
    main()

