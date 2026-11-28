#!/usr/bin/env python3
"""Web dashboard: every part of the project in one page in the browser.

    python app.py                    # http://127.0.0.1:7860, opens the browser
    python app.py --port 8000 --no-browser
    python app.py --models videomae i3d   # load fewer models (less GPU memory)

Pages: overview, video analysis (predictions, sampled frames, timeline),
explainability (occlusion maps, motion test), speed and memory, measured
accuracy on Kinetics-400, live camera, architectures, classes, questions and
answers, system. The models load once in the background when the server starts.
"""

import argparse
import threading
import warnings
import webbrowser

from actionrec.config import LIVE_ORDER, MODELS, use_project_cache

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--models", nargs="+", choices=list(MODELS), default=LIVE_ORDER)
    parser.add_argument("--device", choices=["cuda", "cpu"], default=None)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    use_project_cache()
    import uvicorn

    from dashboard.server import create_app

    app = create_app(args.models, args.device)
    url = f"http://{args.host}:{args.port}"
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, (url,)).start()
    print(f"Dashboard: {url}  (models load in the background, Ctrl+C to stop)")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
