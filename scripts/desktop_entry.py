"""PyInstaller entry point; works both as desktop and background server."""
import multiprocessing

if __name__ == "__main__":
    multiprocessing.freeze_support()
    from matwork.__main__ import main
    raise SystemExit(main())
