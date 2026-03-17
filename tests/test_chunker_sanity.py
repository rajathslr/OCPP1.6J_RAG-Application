"""Quick sanity check for the structural chunker."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml
from ingest.chunkers import get_chunker

with open("config.yaml") as f:
    config = yaml.safe_load(f)

chunker = get_chunker("structural", config)
fake_pages = [
    {
        "page_num": 1,
        "total_pages": 2,
        "text": "4. Operations\n\nSome intro text here.\n\n4.1 Authorize\n\nThe Authorize message is used to authorize a user.",
        "tables": [],
    },
    {
        "page_num": 2,
        "total_pages": 2,
        "text": "4.2 BootNotification\n\nSent by the charge point on startup.",
        "tables": [["Field", "Type"], ["status", "string"]],
    },
]

chunks = chunker.chunk(fake_pages)
print(f"Structural chunker: {len(chunks)} chunks produced")
for c in chunks:
    section = c["metadata"]["section"]
    page = c["metadata"]["page"]
    txt_len = len(c["text"])
    print(f"  [{section}] page={page} len={txt_len}")

assert len(chunks) > 0, "Expected chunks!"
print("SANITY CHECK PASSED")
