"""
Main entry point for the Claude Proxy application.
"""

import uvicorn
from .main import app


def main() -> None:
    """
    Start the Claude Proxy server using uvicorn.
    """
    print("Starting Claude Proxy...")
    uvicorn.run(
        app,
        host=os.environ.get("LISTEN", "127.0.0.1"),
        port=int(os.environ.get("PORT", "8000")),
    )


if __name__ == "__main__":  # pragma: no cover
    main()
