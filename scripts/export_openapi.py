import importlib
import json
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import get_settings


def main() -> None:
    get_settings.cache_clear()
    app_main = importlib.import_module("app.main")
    schema = app_main.app.openapi()

    out_dir = ROOT_DIR / "openapi"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "openapi.json"
    out_file.write_text(json.dumps(schema, indent=2), encoding="utf-8")
    print(f"OpenAPI schema exported to {out_file}")


if __name__ == "__main__":
    main()
