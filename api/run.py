"""Start the API on an event loop aiortc can read UDP with.

Python on Windows defaults to ProactorEventLoop. aiortc's ICE checks still
complete on that loop, but the DTLS handshake packets are never delivered, so
the peer stays "connecting", the browser shows Connected, and the call has no
audio or transcript. The selector loop has to be installed before uvicorn
creates the loop, which is why this wrapper exists.
"""

import asyncio
import sys

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

from uvicorn.main import main

if __name__ == "__main__":
    main()
