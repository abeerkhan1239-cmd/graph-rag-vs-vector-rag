"""Download the Wikipedia articles listed in companies.txt (rendered HTML via the MediaWiki API).

Raw HTML goes to data/raw/ and is parsed separately by parse_corpus.py.
"""
import json, pathlib, time, urllib.error, urllib.parse, urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
UA = "graph-rag-compare/0.1 (portfolio research project; python urllib)"

def fetch(title: str) -> dict:
    q = urllib.parse.urlencode({"action": "parse", "page": title, "prop": "text|displaytitle|revid",
                                "redirects": 1, "format": "json", "formatversion": 2})
    req = urllib.request.Request(f"https://en.wikipedia.org/w/api.php?{q}", headers={"User-Agent": UA})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
            time.sleep(5 * (attempt + 1))  # rate limited: back off
    raise RuntimeError(f"rate limited too often: {title}")

def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for title in (ROOT / "pipeline" / "companies.txt").read_text().split("\n"):
        title = title.strip()
        if not title:
            continue
        out = RAW / (title.replace(" ", "_").replace("/", "_") + ".json")
        if out.exists():
            continue
        data = fetch(title)
        if "error" in data:
            print("MISSING", title, data["error"].get("info"))
            continue
        out.write_text(json.dumps(data["parse"]))
        if data["parse"]["title"] != title:
            print("  redirected:", title, "->", data["parse"]["title"])
        print("ok", title)
        time.sleep(2)

if __name__ == "__main__":
    main()
